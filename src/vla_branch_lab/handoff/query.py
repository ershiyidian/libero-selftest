"""Invariant Teacher label querying and verification."""
from __future__ import annotations
import numpy as np
import torch
from ..plan import seed_for
from ..policies.sampling import sample_skills

QUERY_TEMPERATURE = 1.0
QUERY_TOP_K = 0


def query_teacher_tokens(
    teacher_policy,
    context: np.ndarray | torch.Tensor,
    *,
    seed: int,
    step: int = 0
) -> tuple[np.ndarray, torch.Tensor]:
    """Sample teacher tokens on context using an independent generator.

    The executing policy's generator, queue, and internal state are untouched.
    """
    ctx_tensor = torch.as_tensor(context, device=teacher_policy.device)
    if ctx_tensor.ndim == 2:
        ctx_tensor = ctx_tensor.unsqueeze(0)
    query_seed = seed_for(seed, step, 997)
    gen = torch.Generator(device=teacher_policy.device).manual_seed(query_seed)
    with torch.no_grad():
        sample = sample_skills(
            teacher_policy.prior,
            ctx_tensor,
            teacher_policy.start_token,
            teacher_policy.length,
            QUERY_TEMPERATURE,
            QUERY_TOP_K,
            gen
        )
    tokens = sample.tokens[0].cpu().numpy()
    return tokens, sample.tokens

