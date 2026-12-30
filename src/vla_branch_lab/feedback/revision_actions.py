"""MMD on fixed unique skill sequences plus an explicit outside-bank mass bin.

This is a coarsened action distribution on candidate sequences. Unobserved actions
are not normalized away, and their geometry is not claimed to have been compared.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import torch
from ..io import atomic_json, atomic_npz
from ..policies.sampling import sample_skills
from .revision_objectives import raw_logits, adapt


def bank_probabilities(prior, context, tokens, start_token):
    repeated = context.unsqueeze(0).expand(len(tokens), *context.shape)
    logits = raw_logits(prior, repeated, tokens, start_token)
    log_probs = logits.double().log_softmax(-1)
    return log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1).sum(-1).exp()


def effective_commands(actions: torch.Tensor, *, window: int = 8) -> torch.Tensor:
    applied = actions[:, :window].clamp(-1, 1).clone()
    applied[..., -1] = applied[..., -1].sign()
    return applied


def compose_effective_next8(decoded_actions: torch.Tensor, pending: torch.Tensor,
                            *, delay: int = 2) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose actual next 8 executed actions (pending2 + fresh6) and diagnostic fresh8."""
    k = len(decoded_actions)
    p = pending.reshape(-1, 7)[:delay]
    fresh_count = max(0, 8 - len(p))
    p_expanded = p.unsqueeze(0).expand(k, -1, -1)
    fresh_part = decoded_actions[:, :fresh_count]
    combined = torch.cat((p_expanded, fresh_part), dim=1)[:, :8]
    actual_next8 = effective_commands(combined)
    fresh8 = effective_commands(decoded_actions[:, :8])
    return actual_next8, fresh8


def pending_from_features(features: torch.Tensor, *, delay: int) -> torch.Tensor:
    """Read the valid tail of the left-padded pending window, including delay=0."""
    if not 0 <= delay <= 8:
        raise ValueError("The execution feature schema stores at most eight pending actions")
    pending = features[..., 56:].reshape(*features.shape[:-1], 8, 7)
    return pending[..., 8 - delay:, :]


def action_kernel(actions: torch.Tensor, *, bandwidth: float = 0.25) -> torch.Tensor:
    if bandwidth <= 0:
        raise ValueError("Kernel bandwidth must be positive")
    flat = actions.flatten(1).double()
    squared = torch.cdist(flat, flat).square() / flat.shape[1]
    return torch.exp(-squared / (2 * bandwidth ** 2))


def coarsened_mmd(difference: torch.Tensor, kernel: torch.Tensor) -> torch.Tensor:
    """MMD on discrete candidate support plus orthogonal outside-bank mass bin.

    MMD = diff^T K diff + (sum(diff))^2.
    """
    diff = difference.double()
    k = kernel.double()
    inside = torch.einsum("...i,ij,...j->...", diff, k, diff)
    outside = diff.sum(-1).square()
    return (inside + outside).mean().to(dtype=difference.dtype)


def conditional_mmd_diagnostic(p_student: torch.Tensor, p_teacher: torch.Tensor,
                               kernel: torch.Tensor) -> torch.Tensor:
    """Diagnostic MMD on within-bank normalized distributions (not for training)."""
    s_norm = p_student / (p_student.sum(-1, keepdim=True) + 1e-12)
    t_norm = p_teacher / (p_teacher.sum(-1, keepdim=True) + 1e-12)
    diff = s_norm - t_norm
    return torch.einsum("...i,ij,...j->...", diff, kernel, diff).mean()


def _candidate_tokens(base, teacher, arrays, *, samples: int, seed: int):
    rows = [torch.as_tensor(arrays["common_tokens"], device=base.device),
            torch.as_tensor(arrays["native_teacher_tokens"], device=base.device)]
    for role, policy in enumerate((base, teacher)):
        name = "base_contexts" if role == 0 else "teacher_contexts"
        generator = torch.Generator(device=policy.device).manual_seed(seed + role)
        for endpoint in (1, 3):
            context = torch.as_tensor(arrays[name][endpoint], device=policy.device)[None]
            for _ in range(samples):
                rows.append(sample_skills(policy.prior, context, policy.start_token,
                                           policy.length, 1.0, 0, generator).tokens)
    return torch.unique(torch.cat(rows).long(), dim=0)


@torch.no_grad()
def build_action_banks(base, teacher, cases, output, *, samples: int = 4,
                       seed: int = 0, bandwidth: float = 0.25):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    summaries = []
    for index, case in enumerate(cases):
        arrays = case.arrays
        tokens = _candidate_tokens(base, teacher, arrays, samples=samples, seed=seed + index * 1009)
        full = base.model.autoencoder.decode_actions(tokens)
        delay = case.metadata.get("case", {}).get("delay_steps", 2)
        pending = pending_from_features(torch.as_tensor(
            arrays["execution_features"][2], device=base.device), delay=delay)
        actions, fresh_actions = compose_effective_next8(full, pending, delay=delay)
        kernel = action_kernel(actions, bandwidth=bandwidth)
        fresh_kernel = action_kernel(fresh_actions, bandwidth=bandwidth)
        masses, probabilities = {}, {}
        for role, policy in (("base", base), ("teacher", teacher)):
            contexts = arrays[role + "_contexts"]
            scores = [bank_probabilities(policy.prior, torch.as_tensor(contexts[j], device=policy.device),
                                         tokens, policy.start_token) for j in (1, 2, 3)]
            probabilities[role] = torch.stack(scores)
            masses[role] = probabilities[role].sum(-1).cpu().tolist()
        atomic_npz(output / f"{case.case_id}.npz", tokens=tokens.cpu().numpy(),
                   full_actions=full.cpu().numpy(), effective_actions=actions.cpu().numpy(),
                   fresh_actions=fresh_actions.cpu().numpy(), kernel=kernel.cpu().numpy(),
                   fresh_kernel=fresh_kernel.cpu().numpy(),
                   base_probabilities=probabilities["base"].cpu().numpy(),
                   teacher_probabilities=probabilities["teacher"].cpu().numpy())
        summaries.append({"case_id": case.case_id, "unique_sequences": len(tokens),
                          "support_mass_minus_center_plus": masses})
    atomic_json(output / "summary.json", {
        "samples_per_model_endpoint": samples, "seed": seed, "bandwidth": bandwidth,
        "metric": "Gaussian command kernel (pending2+fresh6) plus outside-bank mass bin",
        "limitations": "Outside-bank action geometry is unobserved; no conditional renormalization.",
        "cases": summaries})
    return summaries


class ActionBankLoss:
    def __init__(self, directories):
        self.banks = {}
        for directory in directories:
            for path in sorted(Path(directory).glob("*.npz")):
                if path.stem in self.banks:
                    raise ValueError(f"Duplicate action bank identity: {path.stem}")
                with np.load(path, allow_pickle=False) as arrays:
                    self.banks[path.stem] = {key: arrays[key].copy() for key in arrays.files}
        if not self.banks:
            raise ValueError("No execution-action banks supplied")

    def __call__(self, policy, batch, adapter, objective):
        losses, student_mass, teacher_mass, cond_mmds = [], [], [], []
        contexts = adapt(batch["contexts"], batch["features"], adapter)
        for row, case_id in enumerate(batch["case_ids"]):
            bank = self.banks[case_id]
            tokens = torch.as_tensor(bank["tokens"], device=policy.device)
            kernel = torch.as_tensor(bank["kernel"], device=policy.device)
            prediction = torch.stack([bank_probabilities(policy.prior, contexts[row, point], tokens,
                                                         policy.start_token) for point in (0, 1)])
            target = torch.as_tensor(bank["teacher_probabilities"][[0, 2]], device=policy.device)
            difference = prediction - target
            if objective == "action_response":
                diff_vec = difference[1] - difference[0]
                # A response-only objective must not hide a common loss of mass
                # at both endpoints by cancelling it in the endpoint difference.
                endpoint_mass = difference.sum(-1).square().mean()
                losses.append(coarsened_mmd(diff_vec, kernel) + endpoint_mass)
            else:
                losses.append(coarsened_mmd(difference, kernel))
            student_mass.append(prediction.sum(-1).mean())
            teacher_mass.append(target.sum(-1).mean())
            cond_mmd = conditional_mmd_diagnostic(prediction.detach(), target, kernel)
            cond_mmds.append(cond_mmd)
        return torch.stack(losses).mean(), {
            "student_bank_mass": torch.stack(student_mass).mean(),
            "teacher_bank_mass": torch.stack(teacher_mass).mean(),
            "conditional_mmd_diagnostic": torch.stack(cond_mmds).mean()}
