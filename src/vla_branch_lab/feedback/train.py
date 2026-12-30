"""Feedback model training across the four quadrants and neighbor baselines.

Adheres strictly to MethodSpec.md, ImplementationSpec.md, and code quality limits.
"""
from __future__ import annotations
import copy
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

from ..assets import load_language
from ..config import Experiment, load_config
from ..continuity.weights import export_prior
from ..policies.quest import QuestPolicy
from ..policies.sampling import score_tokens
from .cache import FeedbackPairCache, get_checkpoint_path, load_cache
from .targets import (
    categorical_kl, contrast_mse, soft_target_kl, transplant_targets
)

OBJECTIVES = ("TT", "BT", "TB", "BB", "inverted_BT", "hard_kd", "tasil", "head_bias")
DEFAULT_UPDATES = 200
DEFAULT_BATCH_SIZE = 8
DEFAULT_LR = 1e-5
DEFAULT_LAMBDA_ANCHOR = 0.1
DEFAULT_BETA_CONTRAST = 0.1
DEFAULT_GRAD_CLIP = 1.0
VAL_EVAL_FREQ = 50


@dataclass(frozen=True)
class FeedbackTrainConfig:
    updates: int = DEFAULT_UPDATES
    batch_size: int = DEFAULT_BATCH_SIZE
    lr: float = DEFAULT_LR
    lambda_anchor: float = DEFAULT_LAMBDA_ANCHOR
    beta_contrast: float = DEFAULT_BETA_CONTRAST
    grad_clip: float = DEFAULT_GRAD_CLIP
    seed: int = 0
    temperature: float = 1.0
    scope: str = "prior"  # "prior" or "head_bias"


def compute_pair_loss(objective: str, logits_s: torch.Tensor,
                      lp_b: torch.Tensor, lp_t: torch.Tensor,
                      beta_contrast: float = DEFAULT_BETA_CONTRAST,
                      temperature: float = 1.0) -> tuple[torch.Tensor, dict]:
    if objective in ("TT", "head_bias"):
        target = transplant_targets(lp_b, lp_t, midpoint_source="teacher", contrast_source="teacher")
        loss = soft_target_kl(logits_s, target, temperature=temperature)
    elif objective == "BT":
        target = transplant_targets(lp_b, lp_t, midpoint_source="base", contrast_source="teacher")
        loss = soft_target_kl(logits_s, target, temperature=temperature)
    elif objective == "inverted_BT":
        target = transplant_targets(lp_b, lp_t, midpoint_source="base", contrast_source="inverted_teacher")
        loss = soft_target_kl(logits_s, target, temperature=temperature)
    elif objective == "TB":
        target = transplant_targets(lp_b, lp_t, midpoint_source="teacher", contrast_source="base")
        loss = soft_target_kl(logits_s, target, temperature=temperature)
    elif objective == "BB":
        target = transplant_targets(lp_b, lp_t, midpoint_source="base", contrast_source="base")
        loss = soft_target_kl(logits_s, target, temperature=temperature)
    elif objective == "hard_kd":
        target_toks = lp_t.argmax(dim=-1)
        loss = F.cross_entropy(logits_s.reshape(-1, logits_s.shape[-1]), target_toks.reshape(-1))
    elif objective == "tasil":
        target = transplant_targets(lp_b, lp_t, midpoint_source="teacher", contrast_source="teacher")
        loss_tt = soft_target_kl(logits_s, target, temperature=temperature)
        loss_fd = contrast_mse(logits_s, lp_t)
        loss = loss_tt + beta_contrast * loss_fd
    else:
        raise ValueError(f"Unknown objective: {objective}")
    return loss, {"pair_loss": float(loss.detach().cpu())}


def compute_anchor_loss(policy_prior, ref_prior, anc_ctx: torch.Tensor,
                        anc_tok: torch.Tensor, start_token: int) -> torch.Tensor:
    _, new_log = score_tokens(policy_prior, anc_ctx, anc_tok, start_token, 1.0)
    with torch.no_grad():
        _, old_log = score_tokens(ref_prior, anc_ctx, anc_tok, start_token, 1.0)
    return categorical_kl(new_log, old_log).mean()


def forward_pair_student(student_prior, s_ctx: torch.Tensor,
                         common_toks: torch.Tensor, start_token: int) -> torch.Tensor:
    ctx_m = s_ctx[:, 0]
    ctx_p = s_ctx[:, 1]
    lp_m = score_tokens(student_prior, ctx_m, common_toks, start_token, 1.0)[1]
    lp_p = score_tokens(student_prior, ctx_p, common_toks, start_token, 1.0)[1]
    return torch.stack((lp_m, lp_p), dim=-2)


def filter_suite_cache(cache: FeedbackPairCache, suite: str) -> dict:
    indices = []
    anc_indices = []
    current_anc = 0
    for i, cid in enumerate(cache.case_ids):
        case_suite = cache.records[i]["case"]["suite"]
        anc_count = cache.records[i]["anchor_count"]
        if case_suite == suite:
            indices.append(i)
            anc_indices.extend(range(current_anc, current_anc + anc_count))
        current_anc += anc_count
    return {
        "student_contexts": cache.student_contexts[indices],
        "common_tokens": cache.common_tokens[indices],
        "base_log_probs": cache.base_log_probs[indices],
        "teacher_log_probs": cache.teacher_log_probs[indices],
        "anchor_contexts": cache.anchor_contexts[anc_indices],
        "anchor_tokens": cache.anchor_tokens[anc_indices],
    }


def evaluate_val_loss(policy_prior, ref_prior, val_data: dict,
                      objective: str, start_token: int, device: str,
                      cfg: FeedbackTrainConfig = FeedbackTrainConfig()) -> dict:
    with torch.no_grad():
        s_ctx = torch.as_tensor(val_data["student_contexts"], device=device)
        pair_losses = []
        for p_idx in (0, 1):
            c_toks = torch.as_tensor(val_data["common_tokens"][:, p_idx], device=device)
            b_lp = torch.as_tensor(val_data["base_log_probs"][:, p_idx], device=device)
            t_lp = torch.as_tensor(val_data["teacher_log_probs"][:, p_idx], device=device)
            logits_s = forward_pair_student(policy_prior, s_ctx, c_toks, start_token)
            p_loss, _ = compute_pair_loss(
                objective, logits_s, b_lp, t_lp,
                beta_contrast=cfg.beta_contrast, temperature=cfg.temperature
            )
            pair_losses.append(p_loss)
        pair_loss = torch.stack(pair_losses).mean()

        a_ctx = torch.as_tensor(val_data["anchor_contexts"], device=device)
        a_tok = torch.as_tensor(val_data["anchor_tokens"], device=device)
        anc_loss = compute_anchor_loss(policy_prior, ref_prior, a_ctx, a_tok, start_token)
        total = pair_loss + cfg.lambda_anchor * anc_loss
    return {"val_total": float(total.cpu()), "val_pair": float(pair_loss.cpu()), "val_anchor": float(anc_loss.cpu())}


def train_step(policy: QuestPolicy, ref_prior, train_data: dict, objective: str,
               opt: torch.optim.Optimizer, rng: np.random.Generator,
               cfg: FeedbackTrainConfig, device: str) -> dict:
    n_pairs = train_data["student_contexts"].shape[0]
    p_indices = rng.choice(n_pairs, cfg.batch_size, replace=True)
    p_sub = rng.integers(0, 2)
    s_ctx = torch.as_tensor(train_data["student_contexts"][p_indices], device=device)
    c_toks = torch.as_tensor(train_data["common_tokens"][p_indices, p_sub], device=device)
    b_lp = torch.as_tensor(train_data["base_log_probs"][p_indices, p_sub], device=device)
    t_lp = torch.as_tensor(train_data["teacher_log_probs"][p_indices, p_sub], device=device)

    logits_s = forward_pair_student(policy.prior, s_ctx, c_toks, policy.start_token)
    loss_pair, pair_metrics = compute_pair_loss(
        objective, logits_s, b_lp, t_lp,
        beta_contrast=cfg.beta_contrast, temperature=cfg.temperature
    )

    n_anc = train_data["anchor_contexts"].shape[0]
    a_indices = rng.choice(n_anc, cfg.batch_size, replace=True)
    a_ctx = torch.as_tensor(train_data["anchor_contexts"][a_indices], device=device)
    a_tok = torch.as_tensor(train_data["anchor_tokens"][a_indices], device=device)
    loss_anc = compute_anchor_loss(policy.prior, ref_prior, a_ctx, a_tok, policy.start_token)

    loss_total = loss_pair + cfg.lambda_anchor * loss_anc
    opt.zero_grad(set_to_none=True)
    loss_total.backward()
    trainable_params = [p for p in policy.prior.parameters() if p.requires_grad]
    grad_norm = torch.nn.utils.clip_grad_norm_(trainable_params, cfg.grad_clip)
    opt.step()

    return {
        "loss_total": float(loss_total.detach().cpu()),
        "loss_pair": pair_metrics["pair_loss"],
        "loss_anchor": float(loss_anc.detach().cpu()),
        "grad_norm": float(grad_norm.cpu()),
    }


def train_feedback_model(suite: str, objective: str, out_dir: Path,
                         cfg: FeedbackTrainConfig = FeedbackTrainConfig(),
                         gpu_id: int = 0) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    device = f"cuda:{gpu_id}"
    from dataclasses import replace
    base_cfg = replace(load_config("configs/base.yaml"), suite=suite)
    emb = load_language(base_cfg)
    base_ckpt = get_checkpoint_path(suite, "ript")
    policy = QuestPolicy(base_cfg, base_ckpt, emb, device=device)
    ref_prior = copy.deepcopy(policy.prior).eval().requires_grad_(False)

    policy.model.eval()
    policy.model.requires_grad_(False)
    if objective == "head_bias" or cfg.scope == "head_bias":
        policy.prior.requires_grad_(False)
        policy.prior.head.bias.requires_grad_(True)
    else:
        policy.prior.requires_grad_(True)

    cache_train_dir = Path("outputs/feedback_revision/cache_train")
    cache_val_dir = Path("outputs/feedback_revision/cache_validation")

    train_data = filter_suite_cache(load_cache(cache_train_dir), suite)
    val_data = filter_suite_cache(load_cache(cache_val_dir), suite)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    trainable_params = [p for p in policy.prior.parameters() if p.requires_grad]
    opt = torch.optim.Adam(trainable_params, lr=cfg.lr)

    history = []
    for step in range(1, cfg.updates + 1):
        rec = train_step(policy, ref_prior, train_data, objective, opt, rng, cfg, device)
        rec["step"] = step
        if step % VAL_EVAL_FREQ == 0 or step == 1 or step == cfg.updates:
            val_metrics = evaluate_val_loss(
                policy.prior, ref_prior, val_data, objective,
                policy.start_token, device, cfg
            )
            rec.update(val_metrics)
        history.append(rec)

    final_path = out_dir / "final.pth"
    torch.save({"model": {k: v.cpu().clone() for k, v in policy.model.state_dict().items()},
                "objective": objective, "suite": suite}, final_path)
    prior_path = out_dir / "prior.pth"
    export_prior(base_ckpt, final_path, prior_path)
    meta = {"suite": suite, "objective": objective, "cfg": asdict(cfg), "final_loss": history[-1]}
    (out_dir / "summary.json").write_text(json.dumps(meta, indent=2))
    (out_dir / "history.json").write_text(json.dumps(history, indent=2))
    return meta
