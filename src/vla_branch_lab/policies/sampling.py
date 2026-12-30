"""Categorical sampling and teacher forcing with explicit intervention semantics."""
from __future__ import annotations

from dataclasses import dataclass
import math
import torch


@dataclass(frozen=True)
class TokenOverride:
    position: int
    value: int | str


@dataclass
class SkillSample:
    tokens: torch.Tensor
    log_probs: torch.Tensor
    first_raw_probs: torch.Tensor
    first_behavior_probs: torch.Tensor
    original_first_token: int


def categorical(logits: torch.Tensor, temperature: float, top_k: int):
    if not math.isfinite(temperature) or temperature <= 0 or not torch.isfinite(logits).all():
        raise ValueError("Categorical logits must be finite and temperature positive and finite")
    if type(top_k) is not int or not 0 <= top_k <= logits.shape[-1]:
        raise ValueError("top_k is outside the vocabulary")
    scaled = logits.float() / temperature
    if not torch.isfinite(scaled).all():
        raise ValueError("Temperature scaling produced nonfinite logits")
    if top_k:
        values, indices = torch.topk(scaled, top_k, dim=-1)
        short_probs = values.softmax(-1)
        probs = torch.zeros_like(scaled).scatter(-1, indices, short_probs)
        return probs, short_probs, indices
    probs = scaled.softmax(-1)
    return probs, probs, None


def entropy(probs: torch.Tensor) -> torch.Tensor:
    return -(probs * probs.clamp_min(1e-30).log()).sum(-1)


def normalized_override(value, length: int) -> TokenOverride | None:
    if value is None:
        return None
    result = value if isinstance(value, TokenOverride) else TokenOverride(0, value)
    if type(result.position) is not int or not 0 <= result.position < length:
        raise ValueError("Intervention position is outside the skill sequence")
    if result.value != "argmax" and type(result.value) is not int:
        raise ValueError("A token override must be an integer or 'argmax'")
    return result


@torch.no_grad()
def sample_skills(prior, context: torch.Tensor, start_token: int, length: int,
                  temperature: float, top_k: int, generator: torch.Generator,
                  first_override: int | str | TokenOverride | None = None,
                  first_probs: torch.Tensor | None = None) -> SkillSample:
    """Replace either one token or the first distribution; never both.

    A distribution swap changes q(z0|observation), while all remaining tokens and
    subsequent chunks use the recipient. A forced position changes that token and
    re-samples its suffix. Neither operation assumes a semantic skill taxonomy.
    """
    if context.shape[0] != 1 or type(length) is not int or length < 1:
        raise ValueError("Expected one environment and a positive skill count")
    override = normalized_override(first_override, length)
    if override is not None and first_probs is not None:
        raise ValueError("Token clamping and distribution replacement are separate interventions")
    prefix = torch.full((1, 1), start_token, device=context.device, dtype=torch.long)
    tokens, log_probs = [], []
    raw = behavior = None
    original_first = -1
    for position in range(length):
        logits = prior(prefix, context)[:, -1, :].float()
        probs, short_probs, indices = categorical(logits, temperature, top_k)
        before_draw = generator.get_state() if position == 0 and first_probs is not None else None
        selected = torch.multinomial(short_probs, 1, generator=generator)
        if indices is not None:
            selected = indices.gather(-1, selected)
        if position == 0:
            raw = logits.softmax(-1)
            original_first = int(selected.item())
            if first_probs is not None:
                incoming = torch.as_tensor(first_probs, device=context.device, dtype=probs.dtype)
                if incoming.shape != probs.shape or not torch.isfinite(incoming).all() or (incoming < 0).any():
                    raise ValueError("First-distribution replacement has invalid shape or values")
                if not torch.allclose(incoming.sum(-1), torch.ones(1, device=context.device), atol=1e-6):
                    raise ValueError("First-distribution replacement must sum to one")
                # Keep the subsequent random-stream position unchanged. With equal
                # distributions this reproduces the ordinary sampler exactly.
                generator.set_state(before_draw)
                probs = incoming
                selected = torch.multinomial(probs, 1, generator=generator)
            behavior = probs
        forced = override is not None and position == override.position
        if forced:
            if override.value == "argmax":
                selected = logits.argmax(-1, keepdim=True)
            else:
                if not 0 <= override.value < logits.shape[-1]:
                    raise ValueError(f"Skill ID {override.value} outside vocabulary")
                selected = torch.full_like(selected, override.value)
        logp = probs.gather(-1, selected).clamp_min(1e-30).log()
        if forced:
            logp = torch.zeros_like(logp)
        tokens.append(selected)
        log_probs.append(logp)
        prefix = torch.cat((prefix, selected), dim=1)
    return SkillSample(torch.cat(tokens, 1), torch.cat(log_probs, 1), raw, behavior, original_first)


def score_tokens(prior, context: torch.Tensor, tokens: torch.Tensor,
                 start_token: int, temperature: float):
    """Teacher-forced full-distribution likelihood, matching training rollouts."""
    if tokens.ndim != 2 or not tokens.numel() or tokens.dtype != torch.long:
        raise ValueError("Expected a nonempty int64 (batch, token_count) token array")
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite")
    start = torch.full((tokens.shape[0], 1), start_token, dtype=torch.long, device=tokens.device)
    prefix = torch.cat((start, tokens[:, :-1]), dim=1)
    logits = prior(prefix, context).float() / temperature
    if not torch.isfinite(logits).all():
        raise FloatingPointError("Nonfinite teacher-forced logits")
    if (tokens < 0).any() or (tokens >= logits.shape[-1]).any():
        raise ValueError("Token outside vocabulary")
    log_probs = logits.log_softmax(-1)
    return log_probs.gather(-1, tokens.unsqueeze(-1)).squeeze(-1), log_probs
