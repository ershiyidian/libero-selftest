"""Function diagnostics are separate from physical success and model selection."""
from __future__ import annotations
from pathlib import Path
import copy
import numpy as np
import torch
from ..io import atomic_json
from .targets import center_logits, transplant_targets, categorical_kl
from .revision_batches import pair_batch
from .revision_objectives import paired_logits, reference_logits


def _rms(tensor):
    return float(tensor.square().mean().sqrt())


def _point_statistics(base, teacher):
    record = {}
    for name, logits in (("base", base), ("teacher", teacher)):
        center = center_logits(logits[2])
        midpoint = (center_logits(logits[1]) + center_logits(logits[3])) / 2
        response = center_logits(logits[3]) - center_logits(logits[1])
        curvature, magnitude = _rms(midpoint - center), _rms(response)
        record[name] = {"curvature_rms": curvature, "response_rms": magnitude,
                         "curvature_to_response": curvature / magnitude if magnitude > 0 else None}
    for name, sources in {"BB": ("base", "base"), "TT": ("teacher", "teacher"),
                          "BT": ("base", "teacher"), "TB": ("teacher", "base")}.items():
        targets = []
        for endpoints in ((0, 2), (2, 4)):
            b = torch.stack([base[i] for i in endpoints], dim=-2)
            t = torch.stack([teacher[i] for i in endpoints], dim=-2)
            targets.append(transplant_targets(b, t, midpoint_source=sources[0], contrast_source=sources[1]))
        left, right = targets[0][..., 1, :], targets[1][..., 0, :]
        sym_kl = (categorical_kl(left, right) + categorical_kl(right, left)).mean() / 2
        record[name + "_shared_endpoint"] = {
            "centered_target_rms": _rms(center_logits(left) - center_logits(right)),
            "symmetric_kl": float(sym_kl)}
    # Numerical control: center_transfer targets share identical o0 reference, so conflict is identically zero.
    ct_left = center_logits(teacher[2]) - center_logits(teacher[2]) + center_logits(base[2])
    ct_right = center_logits(teacher[2]) - center_logits(teacher[2]) + center_logits(base[2])
    ct_sym_kl = (categorical_kl(ct_left, ct_right) + categorical_kl(ct_right, ct_left)).mean() / 2
    record["center_transfer_shared_endpoint"] = {
        "centered_target_rms": _rms(center_logits(ct_left) - center_logits(ct_right)),
        "symmetric_kl": float(ct_sym_kl)}
    return record


def five_point_case(case):
    arrays = case.arrays
    b, t = [torch.as_tensor(arrays[key]).double() for key in ("base_logits", "teacher_logits")]
    rows = [{"positions": name, **_point_statistics(b[:, :, select], t[:, :, select])}
            for name, select in (("j0", slice(0, 1)), ("all", slice(None)))]
    common = torch.as_tensor(arrays["common_tokens"]).long()
    support = {}
    for role, logits in (("base", b), ("teacher", t)):
        selected = logits.log_softmax(-1).gather(-1,
            common[None, ..., None].expand(len(logits), -1, -1, -1)).squeeze(-1)
        prefix_logp = torch.cat((torch.zeros_like(selected[..., :1]),
                                selected.cumsum(-1)[..., :-1]), dim=-1)
        support[role] = {"min_log_prefix_probability": float(prefix_logp.min()),
                         "mean_log_prefix_probability": float(prefix_logp.mean()),
                         "sequence_log_probabilities_by_point": selected.sum(-1).tolist()}
    return {"case_id": case.case_id, "case": case.metadata["case"],
            "function_diagnostics": rows, "common_prefix_support": support}


def diagnose_cases(cases, output):
    rows = [five_point_case(case) for case in cases]
    result = {"case_count": len(rows), "cases": rows,
              "interpretation": "Logit response and target conflict are not correct control or success."}
    atomic_json(Path(output), result)
    return result


def _numeric_recipe(policy, batch, cached, recipe, optimizer_steps):
    prior = copy.deepcopy(policy.prior).eval().requires_grad_(True)
    reference = copy.deepcopy(prior).eval().requires_grad_(False)
    if recipe == "matched_parameter_grad_flags":
        # No backward call reaches this reference: reference_logits detaches it.
        # This isolates forward dispatch from mathematical parameter equality.
        reference.requires_grad_(True)
    initial = {k: v.detach().clone() for k, v in prior.state_dict().items()}
    optimizer = torch.optim.Adam(prior.parameters(), lr=1e-5)
    history = []
    for step in range(optimizer_steps):
        prediction = paired_logits(prior, batch["contexts"], batch["tokens"], policy.start_token)
        target = cached if recipe == "cached_standard" else reference_logits(
            reference, batch["contexts"], batch["tokens"], policy.start_token, paired=True)
        if recipe in ("online_stationary", "matched_parameter_grad_flags"):
            loss = categorical_kl(prediction, target).mean()
        else:
            logp, logq = target.detach().log_softmax(-1), prediction.log_softmax(-1)
            loss = (logp.exp() * (logp - logq)).sum(-1).mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(prior.parameters(), 1.)
        optimizer.step()
        change = max(float((v - initial[k]).abs().max()) for k, v in prior.state_dict().items())
        history.append({"step": step + 1, "loss": float(loss.detach()),
            "gradient_norm_before_clip": float(gradient), "maximum_parameter_change": change,
            "centered_input_difference": float((center_logits(prediction.detach()) - center_logits(target)).abs().max())})
    return {"recipe": recipe, "history": history}


def numerical_probe(policy, cases, output, *, optimizer_steps=3, batch_size=8):
    indices = np.arange(batch_size) % len(cases)
    batch = pair_batch(cases, indices, np.zeros(batch_size, dtype=np.int64), device=str(policy.device))
    cached = torch.as_tensor(np.stack([cases[int(i)].arrays["base_logits"][[1, 3], 0].transpose(1, 0, 2)
                                      for i in indices]), device=policy.device)
    rows = [_numeric_recipe(policy, batch, cached, recipe, optimizer_steps)
            for recipe in ("cached_standard", "online_standard", "online_stationary", "matched_parameter_grad_flags")]
    result = {"batch_size": batch_size, "optimizer_steps": optimizer_steps, "recipes": rows,
              "scope": "Real prior only; not a robot performance experiment"}
    atomic_json(Path(output), result)
    return result
