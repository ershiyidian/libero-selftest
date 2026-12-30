"""Terminal-reward leave-one-out advantages and token-level clipped optimization."""
from __future__ import annotations

import torch


def leave_one_out(rewards: torch.Tensor) -> torch.Tensor:
    if rewards.ndim != 1 or len(rewards) < 2 or not torch.isfinite(rewards).all():
        raise ValueError("A group requires at least two finite scalar rewards")
    return (len(rewards) * rewards - rewards.sum()) / (len(rewards) - 1)


def clipped_terms(new_logp, old_logp, advantages, epsilon: float,
                  all_logp=None, reference_logp=None):
    ratio = (new_logp - old_logp).exp()
    if not torch.isfinite(ratio).all():
        raise FloatingPointError("Nonfinite likelihood ratio; inspect optimizer settings and stored likelihoods")
    unclipped = ratio * advantages
    clipped = ratio.clamp(1 - epsilon, 1 + epsilon) * advantages
    losses = -torch.minimum(unclipped, clipped)
    clip_fraction = (torch.abs(ratio - 1) > epsilon).float()
    entropies = torch.zeros_like(losses)
    divergences = torch.zeros_like(losses)
    if all_logp is not None:
        probabilities = all_logp.exp()
        entropies = -(probabilities * all_logp).sum(-1)
        if reference_logp is not None:
            divergences = (probabilities * (all_logp - reference_logp)).sum(-1)
    return losses, entropies, divergences, clip_fraction
