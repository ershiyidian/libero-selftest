"""Comparable losses on shared observations; no gradients through token sampling."""
from __future__ import annotations
from dataclasses import dataclass
import torch
import torch.nn.functional as F
from .targets import (categorical_kl, categorical_js, soft_target_kl,
                      transplant_targets, center_transfer_targets, contrast_mse)

OBJECTIVES = ("TT", "BT", "TB", "BB", "BT_reverse", "BT_shuffle", "hard_kd",
              "FD", "BC", "bias", "TT_invariant", "BT_invariant", "TT_augmented",
              "center_transfer", "response_center", "action_mmd", "action_response")


@dataclass(frozen=True)
class FitOptions:
    updates: int = 200
    batch_size: int = 8
    learning_rate: float = 1e-5
    lambda_anchor: float = 0.1
    beta_contrast: float = 0.1
    lambda_appearance: float = 0.1
    temperature: float = 1.0
    grad_clip: float = 1.0
    data_seed: int = 1
    optimizer_seed: int = 0
    positions: str = "all"
    context_mode: str = "none"
    adapter_hidden: int = 64


def raw_logits(prior, contexts, tokens, start_token):
    start = torch.full((len(tokens), 1), start_token, device=tokens.device, dtype=torch.long)
    prefix = torch.cat((start, tokens[:, :-1]), dim=1)
    if contexts.is_floating_point() and not contexts.requires_grad:
        contexts = contexts.detach().requires_grad_(True)
    with torch.enable_grad():
        with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True,
                                           enable_mem_efficient=False):
            return prior(prefix, contexts).float()


def paired_logits(prior, contexts, tokens, start_token):
    batch, endpoints = contexts.shape[:2]
    duplicated = tokens[:, None].expand(-1, endpoints, -1).reshape(batch * endpoints, -1)
    result = raw_logits(prior, contexts.flatten(0, 1), duplicated, start_token)
    return result.reshape(batch, endpoints, *result.shape[1:]).permute(0, 2, 1, 3)


def reference_logits(prior, contexts, tokens, start_token, *, paired=False):
    # Frozen reference and student use the same gradient-enabled forward path.
    # Detaching the output keeps all target/reference parameters fixed.
    forward = paired_logits if paired else raw_logits
    with torch.enable_grad():
        ctx = contexts if contexts.requires_grad else contexts.detach().requires_grad_(True)
        result = forward(prior, ctx, tokens, start_token)
    return result.detach()


def adapt(contexts, features, adapter):
    return contexts if adapter is None else adapter(contexts, features)


def paired_objective(objective, student, base, teacher, options: FitOptions, *,
                     teacher_center=None, base_center=None):
    if options.positions == "j0":
        student, base, teacher = [x[:, :1] for x in (student, base, teacher)]
    elif options.positions != "all":
        raise ValueError("positions must be 'all' or 'j0'")
    if objective == "hard_kd":
        return F.cross_entropy(student.flatten(0, -2), teacher.argmax(-1).flatten()), {}
    if objective == "response_center":
        response = contrast_mse(student, teacher)
        return options.beta_contrast * response, {"contrast_mse": response}
    if objective == "center_transfer":
        if teacher_center is None or base_center is None:
            raise ValueError("center_transfer requires explicit teacher_center and base_center")
        tc = teacher_center[:, :1] if options.positions == "j0" else teacher_center
        bc = base_center[:, :1] if options.positions == "j0" else base_center
        target = center_transfer_targets(teacher, tc, bc)
        kl = soft_target_kl(student, target, temperature=options.temperature)
        return kl, {"target_kl": kl}
    names = {"TT": ("teacher", "teacher"), "bias": ("teacher", "teacher"),
             "TT_invariant": ("teacher", "teacher"), "TT_augmented": ("teacher", "teacher"),
             "FD": ("teacher", "teacher"), "BT": ("base", "teacher"),
             "BT_shuffle": ("base", "teacher"), "BT_invariant": ("base", "teacher"),
             "TB": ("teacher", "base"), "BB": ("base", "base"),
             "BT_reverse": ("base", "reflect_delta")}
    midpoint, contrast = names[objective]
    target = transplant_targets(base, teacher, midpoint_source=midpoint,
                                contrast_source=contrast)
    kl = soft_target_kl(student, target, temperature=options.temperature)
    metrics = {"target_kl": kl}
    loss = kl
    if objective == "FD":
        response = contrast_mse(student, teacher)
        metrics["contrast_mse"] = response
        loss = loss + options.beta_contrast * response
    return loss, metrics


def native_bc(prior, batch, start_token, adapter):
    contexts = adapt(batch["contexts"], batch["features"], adapter).flatten(0, 1)
    tokens = batch["native_tokens"].flatten(0, 1)
    logits = raw_logits(prior, contexts, tokens, start_token)
    return F.cross_entropy(logits.flatten(0, -2), tokens.flatten())


def student_appearance_invariance(prior, batch, start_token, adapter):
    """Student clean observation vs appearance nuisance JS divergence."""
    clean_center = adapt(batch["center"], batch["center_features"], adapter)
    appearance = adapt(batch["appearance"], batch["center_features"], adapter)
    clean_logits = raw_logits(prior, clean_center, batch["tokens"], start_token)
    appearance_logits = raw_logits(prior, appearance, batch["tokens"], start_token)
    return categorical_js(clean_logits, appearance_logits).mean()


def center_and_appearance(prior, reference, batch, start_token, adapter):
    target = reference_logits(reference, batch["center"], batch["tokens"], start_token)
    center = adapt(batch["center"], batch["center_features"], adapter)
    appearance = adapt(batch["appearance"], batch["center_features"], adapter)
    center_logits = raw_logits(prior, center, batch["tokens"], start_token)
    appearance_logits = raw_logits(prior, appearance, batch["tokens"], start_token)
    return (categorical_kl(center_logits, target).mean(),
            categorical_kl(appearance_logits, target).mean())
