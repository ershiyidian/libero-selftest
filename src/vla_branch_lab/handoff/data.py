"""Dataset views, quota accounting, and anchor integration for handoff branches."""
from __future__ import annotations
from dataclasses import dataclass, field
from pathlib import Path
import numpy as np
import torch
from .spec import (
    HandoffCaseRecord, BranchOutcome, ALL_BRANCHES
)

DEFAULT_BATCH_SIZE = 8


@dataclass(frozen=True)
class HandoffDataView:
    branch: str
    contexts: np.ndarray = field(repr=False)
    tokens: np.ndarray = field(repr=False)
    anchor_contexts: np.ndarray = field(repr=False)
    anchor_tokens: np.ndarray = field(repr=False)
    planned_chunks_total: int
    actual_chunks_total: int
    quota_shortfall_total: int
    is_quota_matched: bool
    case_count: int
    shared_chunks_total: int = 0

    def __post_init__(self):
        if len(self.contexts) != len(self.tokens):
            raise ValueError("Contexts and tokens counts must match")
        if len(self.anchor_contexts) != len(self.anchor_tokens):
            raise ValueError("Anchor contexts and tokens counts must match")


def extract_branch_data(
    records: list[HandoffCaseRecord],
    branch: str,
    *,
    require_matched_quota: bool = False
) -> tuple[np.ndarray, np.ndarray, int, int, int, bool]:
    if branch not in ALL_BRANCHES:
        raise ValueError(f"Unknown branch: {branch}")
    ctx_list, tok_list = [], []
    planned_tot = actual_tot = shortfall_tot = 0
    all_matched = True
    for rec in records:
        if branch not in rec.branches:
            raise KeyError(f"Case {rec.case_id} missing branch {branch}")
        outcome: BranchOutcome = rec.branches[branch]
        if len(rec.shared_tokens) < rec.shared_correction_chunks:
            all_matched = False
            if require_matched_quota:
                raise ValueError(f"Shared correction quota shortfall in case {rec.case_id}")
        planned_tot += outcome.planned_chunks
        actual_tot += outcome.actual_chunks
        shortfall_tot += outcome.quota_shortfall
        if not outcome.is_quota_matched:
            all_matched = False
            if require_matched_quota:
                raise ValueError(
                    f"Quota shortfall in case {rec.case_id} ({outcome.quota_shortfall} chunks). "
                    "Strict matched comparison requires full quota."
                )
        if len(rec.shared_contexts) > 0:
            ctx_list.append(rec.shared_contexts)
            tok_list.append(rec.shared_tokens)
        if len(outcome.contexts) > 0:
            ctx_list.append(outcome.contexts)
            tok_list.append(outcome.tokens)
    contexts = np.concatenate(ctx_list, axis=0) if ctx_list else np.empty((0, 2, 384), dtype=np.float32)
    tokens = np.concatenate(tok_list, axis=0) if tok_list else np.empty((0, 8), dtype=np.int64)
    return contexts, tokens, planned_tot, actual_tot, shortfall_tot, all_matched


def build_handoff_views(
    records: list[HandoffCaseRecord],
    anchors: list[dict],
    *,
    require_matched_quota: bool = False
) -> dict[str, HandoffDataView]:
    anc_ctx = [a["context"] for a in anchors]
    anc_tok = [a["tokens"] for a in anchors]
    anchor_contexts = np.concatenate(anc_ctx, axis=0) if anc_ctx else np.empty((0, 2, 384), dtype=np.float32)
    anchor_tokens = np.concatenate(anc_tok, axis=0) if anc_tok else np.empty((0, 8), dtype=np.int64)

    views = {}
    for branch in ALL_BRANCHES:
        contexts, tokens, planned, actual, shortfall, matched = extract_branch_data(
            records, branch, require_matched_quota=require_matched_quota
        )
        views[branch] = HandoffDataView(
            branch=branch, contexts=contexts, tokens=tokens,
            anchor_contexts=anchor_contexts, anchor_tokens=anchor_tokens,
            planned_chunks_total=planned, actual_chunks_total=actual,
            quota_shortfall_total=shortfall, is_quota_matched=matched,
            case_count=len(records), shared_chunks_total=sum(len(r.shared_tokens) for r in records)
        )
    return views


class HandoffBatchSampler:
    """Deterministic batch sampler sharing schedule across branches."""
    def __init__(self, data_size: int, anchor_size: int, *, updates: int, batch_size: int, seed: int):
        if min(data_size, anchor_size, updates, batch_size) < 1:
            raise ValueError("BC needs nonempty supervision and anchors, positive updates and batch size")
        self.updates = updates
        self.batch_size = batch_size
        rng = np.random.default_rng(seed)
        self.data_indices = rng.integers(0, data_size, size=(updates, batch_size))
        self.anchor_indices = rng.integers(0, anchor_size, size=(updates, batch_size))

    def get_batch(self, view: HandoffDataView, step: int, device: torch.device):
        d_idx = self.data_indices[step]
        a_idx = self.anchor_indices[step]
        batch = {
            "contexts": torch.as_tensor(view.contexts[d_idx], device=device),
            "tokens": torch.as_tensor(view.tokens[d_idx], device=device, dtype=torch.long),
            "anchor_contexts": torch.as_tensor(view.anchor_contexts[a_idx], device=device),
            "anchor_tokens": torch.as_tensor(view.anchor_tokens[a_idx], device=device, dtype=torch.long),
        }
        return batch
