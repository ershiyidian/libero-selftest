"""Ordinary BC with shared original-policy anchors; no response loss."""
from dataclasses import dataclass, asdict
from pathlib import Path
import copy
import numpy as np
import torch
import torch.nn.functional as F
from ..io import atomic_json, atomic_npz
from ..feedback.targets import categorical_kl
from ..feedback.revision_learning import save_model
from ..feedback.revision_objectives import raw_logits, reference_logits
from .data import HandoffBatchSampler


@dataclass(frozen=True)
class HandoffTrainOptions:
    updates: int = 200
    batch_size: int = 8
    learning_rate: float = 1e-5
    lambda_anchor: float = 0.1
    seed: int = 0
    name: str = "handoff_bc"

    def __post_init__(self):
        if min(self.updates, self.batch_size) < 1 or self.learning_rate <= 0 or self.lambda_anchor < 0:
            raise ValueError("Invalid BC training settings")


def _compute_bc_loss(prior, contexts, tokens, start_token):
    logits = raw_logits(prior, contexts, tokens, start_token)
    return F.cross_entropy(logits.flatten(0, -2), tokens.flatten())


def _compute_anchor_loss(prior, reference, contexts, tokens, start_token):
    target = reference_logits(reference, contexts, tokens, start_token)
    logits = raw_logits(prior, contexts, tokens, start_token)
    return categorical_kl(logits, target).mean()


def evaluate_view(policy, view, batch_size):
    total, count = 0., 0
    for start in range(0, len(view.tokens), batch_size):
        contexts = torch.as_tensor(view.contexts[start:start + batch_size], device=policy.device)
        tokens = torch.as_tensor(view.tokens[start:start + batch_size], device=policy.device)
        loss = _compute_bc_loss(policy.prior, contexts, tokens, policy.start_token)
        total += float(loss.detach()) * len(tokens)
        count += len(tokens)
    if count == 0:
        raise ValueError("Validation has no real supervision")
    return total / count


def train_handoff_model(policy, view, output_dir, *, options=None, validation=None, provenance=None):
    opts = options or HandoffTrainOptions()
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if (output / "final.pth").exists():
        raise FileExistsError(f"Training output already exists: {output}")
    torch.manual_seed(opts.seed)
    policy.model.eval().requires_grad_(False)
    policy.prior.requires_grad_(True)
    # Match the proven reference/student forward dispatch. The reference is not
    # in the optimizer and its output is detached, not put through another path.
    reference = copy.deepcopy(policy.prior).eval()
    parameters = list(policy.prior.parameters())
    optimizer = torch.optim.Adam(parameters, lr=opts.learning_rate)
    sampler = HandoffBatchSampler(len(view.contexts), len(view.anchor_contexts),
                                  updates=opts.updates, batch_size=opts.batch_size, seed=opts.seed)
    atomic_npz(output / "schedule.npz", supervision=sampler.data_indices, anchors=sampler.anchor_indices)
    initial_validation = None if validation is None else evaluate_view(policy, validation, opts.batch_size)
    history = []
    for step in range(opts.updates):
        batch = sampler.get_batch(view, step, policy.device)
        bc = _compute_bc_loss(policy.prior, batch["contexts"], batch["tokens"], policy.start_token)
        anchor = _compute_anchor_loss(policy.prior, reference, batch["anchor_contexts"],
                                      batch["anchor_tokens"], policy.start_token)
        total = bc + opts.lambda_anchor * anchor
        optimizer.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(parameters, 1.)
        optimizer.step()
        history.append({"update": step + 1, "bc": float(bc.detach()), "anchor": float(anchor.detach()),
                        "total": float(total.detach()), "gradient_norm_before_clip": float(norm)})
    metadata = {"objective": "ordinary_BC_with_Base_anchors", "branch": view.branch,
        "family": "handoff_" + view.branch,
        "options": {**asdict(opts), "optimizer_seed": opts.seed},
        "data_stats": {"planned_extra_chunks": view.planned_chunks_total,
            "actual_extra_chunks": view.actual_chunks_total, "shared_chunks": view.shared_chunks_total,
            "quota_shortfall": view.quota_shortfall_total, "is_quota_matched": view.is_quota_matched,
            "case_count": view.case_count}, "provenance": provenance or {}}
    final_validation = None if validation is None else evaluate_view(policy, validation, opts.batch_size)
    save_model(policy, None, output / "final.pth", metadata)
    atomic_json(output / "history.json", history)
    summary = {**metadata, "updates": len(history), "initial_validation_ce": initial_validation,
               "validation_ce": final_validation, "final_batch": history[-1]}
    atomic_json(output / "summary.json", summary)
    return summary
