"""Feedback cache builder, serialization, and paired representation extraction.

Adheres strictly to MethodSpec.md, ImplementationSpec.md, and code quality limits.
"""
from __future__ import annotations
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Sequence
import numpy as np
import torch

from ..branching.core import copy_obs
from ..config import Sampling
from ..envs.libero import LiberoEnvironment
from ..policies.quest import QuestPolicy
from ..policies.sampling import score_tokens
from .pairs import (
    ContinuationOptions, PairCase, execute_continuation, replay_and_branch
)

DEFAULT_CUT_STEP = 32
DEFAULT_SETTLE_STEPS = 5
VARIANTS = (-1, 0, 1)
AXIS_Y = (0.0, 1.0, 0.0)
DISPLACEMENT_M = 0.01
DELAY_STEPS = 2
TEACHER_REPEATS = 2

GOAL_TASK_ID = 5
GOAL_TASK_NAME = "push_the_plate_to_the_front_of_the_stove"
GOAL_OBJECT = "plate_1"
SPATIAL_TASK_ID = 0
SPATIAL_TASK_NAME = (
    "pick_up_the_black_bowl_between_the_plate_and_the_ramekin_and_place_it_on_the_plate"
)
SPATIAL_OBJECT = "akita_black_bowl_1"


@dataclass(frozen=True)
class FeedbackPairCache:
    case_ids: list[str]
    student_contexts: np.ndarray
    teacher_contexts: np.ndarray
    center_contexts: np.ndarray
    common_tokens: np.ndarray
    base_log_probs: np.ndarray
    teacher_log_probs: np.ndarray
    anchor_contexts: np.ndarray
    anchor_tokens: np.ndarray
    records: list[dict]


def get_checkpoint_path(suite: str, policy_name: str) -> str:
    mapping = {
        "libero_goal": {
            "ript": "checkpoints/LIBERO_GOAL_ript.pth",
            "sft": "checkpoints/LIBERO_GOAL_sft.pth",
            "short": "checkpoints/restored_v10_goal_short_seed000.pth",
        },
        "libero_spatial": {
            "ript": "checkpoints/LIBERO_SPATIAL_ript.pth",
            "sft": "checkpoints/LIBERO_SPATIAL_sft.pth",
            "short": "checkpoints/restored_v9_last4_seed000.pth",
        },
    }
    return mapping[suite][policy_name]


def _build_suite_cases(suite: str, task_id: int, task_name: str,
                       obj_name: str, state_range: Sequence[int],
                       eps_per_state: int, run_name: str) -> list[PairCase]:
    cases = []
    source_dir = Path("outputs") / ("v10" if suite == "libero_goal" else "v7") / run_name / "episodes"
    for st in state_range:
        matching = []
        for f in sorted(source_dir.glob("*.json")):
            rec = json.loads(f.read_text())
            if rec.get("task_id") == task_id and rec.get("state_id") == st and rec.get("condition") == "delay_two":
                matching.append((rec["episode_id"], rec["environment_seed"]))
        for ep_idx in range(min(eps_per_state, len(matching))):
            ep_id, env_seed = matching[ep_idx]
            tag = f"{suite.split('_')[1]}_t{task_id}_s{st:02d}_e{ep_idx}"
            cases.append(PairCase(
                case_id=f"case_{tag}", suite=suite, task_id=task_id, task_name=task_name,
                initial_state_id=st, environment_seed=env_seed, source_policy="native_ript",
                source_run=run_name, source_episode=ep_id, cut_step=DEFAULT_CUT_STEP,
                movable_object=obj_name, displacement_axis=AXIS_Y, displacement_m=DISPLACEMENT_M,
                delay_steps=DELAY_STEPS
            ))
    return cases


def build_d2_cases(split: str = "train") -> list[PairCase]:
    if split == "train":
        st_range = range(20, 28)
        eps_count = 2
        goal_run = "sources_goal_train"
        spatial_run = "sources_spatial_train"
    elif split == "validation":
        st_range = range(28, 32)
        eps_count = 1
        goal_run = "sources_goal_validation"
        spatial_run = "sources_spatial_validation"
    else:
        raise ValueError(f"Unknown split: {split}")

    goal_cases = _build_suite_cases(
        "libero_goal", GOAL_TASK_ID, GOAL_TASK_NAME, GOAL_OBJECT,
        st_range, eps_count, goal_run
    )
    spatial_cases = _build_suite_cases(
        "libero_spatial", SPATIAL_TASK_ID, SPATIAL_TASK_NAME, SPATIAL_OBJECT,
        st_range, eps_count, spatial_run
    )
    return goal_cases + spatial_cases


def load_source_trace(case: PairCase):
    prefix_dir = Path("outputs") / ("v10" if case.suite == "libero_goal" else "v7") / case.source_run
    traj_path = prefix_dir / "trajectories" / f"{case.source_episode}.npz"
    rec_path = prefix_dir / "episodes" / f"{case.source_episode}.json"
    trace = dict(np.load(traj_path))
    record = json.loads(rec_path.read_text())
    return trace, record


@torch.no_grad()
def _sample_candidate_tokens(p_base: QuestPolicy, p_teacher: QuestPolicy,
                             obs_0: dict, task_id: int, cut_step: int) -> torch.Tensor:
    p_base.reset(1234, Sampling(temperature=1.0, top_k=0))
    p_teacher.reset(5678, Sampling(temperature=1.0, top_k=0))
    sample_b = p_base.act(obs_0, task_id, cut_step)
    sample_t = p_teacher.act(obs_0, task_id, cut_step)
    p_base.reset(1234, Sampling(temperature=1.0, top_k=0))
    p_teacher.reset(5678, Sampling(temperature=1.0, top_k=0))
    toks_b = torch.as_tensor(sample_b[1].tokens, device=p_base.device).unsqueeze(0)
    toks_t = torch.as_tensor(sample_t[1].tokens, device=p_teacher.device).unsqueeze(0)
    return torch.cat((toks_b, toks_t), dim=0)


@torch.no_grad()
def _compute_scored_log_probs(policy: QuestPolicy, ctx_m: torch.Tensor,
                              ctx_p: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
    lps = []
    for p_idx in range(tokens.shape[0]):
        single_tok = tokens[p_idx:p_idx + 1]
        lp_m = score_tokens(policy.prior, ctx_m, single_tok, policy.start_token, 1.0)[1]
        lp_p = score_tokens(policy.prior, ctx_p, single_tok, policy.start_token, 1.0)[1]
        lps.append(torch.stack((lp_m, lp_p), dim=-2))
    return torch.cat(lps, dim=0)


@torch.no_grad()
def extract_case_cache(env: LiberoEnvironment, p_base: QuestPolicy,
                       p_teacher: QuestPolicy, case: PairCase):
    trace, record = load_source_trace(case)
    obs_map = {}
    rollouts = []
    horizon = env.cfg.horizon
    for var in VARIANTS:
        _, set_obs, _, _, _ = replay_and_branch(env, trace, record, case, var, DEFAULT_SETTLE_STEPS)
        obs_map[var] = set_obs
        for rep in range(TEACHER_REPEATS):
            _, cur_set_obs, cur_q, cur_seen, cur_settle_step = replay_and_branch(
                env, trace, record, case, var, DEFAULT_SETTLE_STEPS
            )
            seed = int(case.environment_seed + rep * 10007 + (var + 1) * 31)
            opts = ContinuationOptions(
                task_id=case.task_id, seed=seed,
                start_step=case.cut_step + DEFAULT_SETTLE_STEPS,
                horizon=horizon, settle_success=cur_seen,
                settle_first_success=cur_settle_step
            )
            res = execute_continuation(env, p_teacher, cur_q, cur_set_obs, opts)
            rollouts.append({
                "variant": var, "repeat": rep, "success": res["success"],
                "first_success_step": res["first_success_step"],
                "dwell_steps": res["dwell_steps"], "steps": res["steps"]
            })

    common_toks = _sample_candidate_tokens(p_base, p_teacher, obs_map[0], case.task_id, case.cut_step)
    ctx_b_m = p_base.context(obs_map[-1], case.task_id)
    ctx_b_p = p_base.context(obs_map[1], case.task_id)
    ctx_t_m = p_teacher.context(obs_map[-1], case.task_id)
    ctx_t_p = p_teacher.context(obs_map[1], case.task_id)
    ctx_b_0 = p_base.context(obs_map[0], case.task_id)

    lp_b = _compute_scored_log_probs(p_base, ctx_b_m, ctx_b_p, common_toks)
    lp_t = _compute_scored_log_probs(p_teacher, ctx_t_m, ctx_t_p, common_toks)

    keep = trace["chunk_steps"] < case.cut_step
    anc_ctx = trace["student_contexts"][keep].copy()
    anc_tok = trace["chunk_tokens"][keep].copy()

    return {
        "case": asdict(case),
        "rollouts": rollouts,
        "student_contexts": torch.stack((ctx_b_m[0], ctx_b_p[0]), dim=0).detach().cpu().numpy(),
        "teacher_contexts": torch.stack((ctx_t_m[0], ctx_t_p[0]), dim=0).detach().cpu().numpy(),
        "center_contexts": ctx_b_0[0].detach().cpu().numpy(),
        "common_tokens": common_toks.detach().cpu().numpy(),
        "base_log_probs": lp_b.detach().cpu().numpy(),
        "teacher_log_probs": lp_t.detach().cpu().numpy(),
        "anchor_contexts": anc_ctx,
        "anchor_tokens": anc_tok,
    }


def save_cache(cache: FeedbackPairCache, target_dir: Path) -> None:
    target_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        target_dir / "pairs.npz",
        case_ids=np.asarray(cache.case_ids),
        student_contexts=cache.student_contexts,
        teacher_contexts=cache.teacher_contexts,
        center_contexts=cache.center_contexts,
        common_tokens=cache.common_tokens,
        base_log_probs=cache.base_log_probs,
        teacher_log_probs=cache.teacher_log_probs,
        anchor_contexts=cache.anchor_contexts,
        anchor_tokens=cache.anchor_tokens,
    )
    meta = {"case_ids": cache.case_ids, "records": cache.records}
    (target_dir / "pairs.json").write_text(json.dumps(meta, indent=2))


def load_cache(target_dir: Path) -> FeedbackPairCache:
    target_dir = Path(target_dir)
    z = np.load(target_dir / "pairs.npz")
    meta = json.loads((target_dir / "pairs.json").read_text())
    return FeedbackPairCache(
        case_ids=meta["case_ids"],
        student_contexts=z["student_contexts"],
        teacher_contexts=z["teacher_contexts"],
        center_contexts=z["center_contexts"],
        common_tokens=z["common_tokens"],
        base_log_probs=z["base_log_probs"],
        teacher_log_probs=z["teacher_log_probs"],
        anchor_contexts=z["anchor_contexts"],
        anchor_tokens=z["anchor_tokens"],
        records=meta["records"],
    )
