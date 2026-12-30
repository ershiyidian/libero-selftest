"""Three annotation supports, one fixed correction, ordinary BC downstream."""
import numpy as np
from ..config import Sampling
from ..envs.perturbations import ActionDelay
from ..plan import seed_for
from ..feedback.revision_rollout import Segment, run_segment, snapshot
from .spec import BranchOutcome, HandoffCaseRecord, completion_phase
from .runtime import (InapplicableSource, read_source, reset_source, restore_parent,
                      replay_actions, labelled_segment, verify_execution_invariance)


def _outcome(branch, result, planned, handoff_step, delay, *, warmup=None, correction_start=None):
    summary, raw, _, _, contexts, tokens, times = result
    first = summary["first_success_step"]
    if warmup is not None:
        warm_summary, warm_raw = warmup
        raw = {**raw, **{"warmup_" + k: v for k, v in warm_raw.items()}}
        if warm_summary["first_success_step"] is not None:
            first = warm_summary["first_success_step"]
    else:
        warm_summary = {"executed_segment_steps": 0, "policy_calls": 0}
    actual = len(tokens)
    expert = branch == "expert_continuation"
    phase = completion_phase(first, handoff_step, delay, teacher=expert, correction_start=correction_start)
    if branch == "ordinary_onpolicy" and first is not None:
        phase = "student_applied_completed"
    return BranchOutcome(branch, planned, actual, planned - actual,
        actual == planned, first is not None, first, phase,
        summary["executed_segment_steps"] + warm_summary["executed_segment_steps"],
        actual, contexts, tokens, raw["proposed_actions"], raw["applied_actions"],
        raw=raw, sample_steps=times,
        teacher_control_calls=summary["policy_calls"] if expert else 0,
        student_control_calls=0 if expert else summary["policy_calls"] + warm_summary["policy_calls"],
        annotation_only_calls=0 if expert else actual)


def collect_handoff_case(env, student, teacher, *, parent, cfg):
    _, source = read_source(parent)
    cut = parent.cut_step
    handoff = cut + cfg.correction_chunks * 8
    end = handoff + cfg.continuation_chunks * 8
    if cut % 8 or end > cfg.horizon:
        raise ValueError("Explicit cut must be a chunk boundary with a complete planned label window")
    case_seed = seed_for(cfg.seed, parent.task_id, parent.state_id, parent.repeat, cut)
    query_seed = seed_for(case_seed, 301)
    # Native regeneration preserves the actual student's RNG and internal chunk
    # queue for ordinary on-policy. These extra replay calls are recorded as cost.
    obs = reset_source(env, parent)
    queue = ActionDelay(parent.delay_steps)
    student.reset(parent.source_policy_seed, Sampling(temperature=1., top_k=0))
    prefix, prefix_raw, obs, queue = run_segment(env, student, obs, queue,
        Segment(parent.task_id, 0, cut, tail_steps=0))
    if prefix["success"]:
        raise InapplicableSource("source_already_succeeded_by_cut")
    if not np.array_equal(prefix_raw["applied_actions"], source["applied_actions"][:cut]):
        raise ValueError("Source checkpoint/sampling does not regenerate its recorded prefix")
    warm, warm_raw, obs, queue = run_segment(env, student, obs, queue,
        Segment(parent.task_id, cut, handoff, tail_steps=0),
        history=source["applied_actions"][:cut])
    ordinary = labelled_segment(env, student, teacher, student, obs, queue,
        task=parent.task_id, start=warm["total_steps"], end=end, seed=query_seed,
        history=np.concatenate((source["applied_actions"][:cut], warm_raw["applied_actions"])),
        first_success=warm["first_success_step"])
    ordinary_out = _outcome("ordinary_onpolicy", ordinary, cfg.continuation_chunks,
                           handoff, parent.delay_steps, warmup=(warm, warm_raw))
    obs, queue = restore_parent(env, parent, source)
    teacher.reset(seed_for(case_seed, 101), Sampling(temperature=1., top_k=0))
    correction = labelled_segment(env, teacher, teacher, student, obs, queue,
        task=parent.task_id, start=cut, end=handoff, seed=query_seed, expert=True,
        history=source["applied_actions"][:cut])
    corr, corr_raw, obs, queue, corr_ctx, corr_tok, _ = correction
    actual_handoff = corr["total_steps"]
    history = np.concatenate((source["applied_actions"][:cut], corr_raw["applied_actions"]))
    expert = labelled_segment(env, teacher, teacher, student, obs, queue,
        task=parent.task_id, start=actual_handoff, end=end, seed=query_seed,
        expert=True, history=history, first_success=corr["first_success_step"])
    expert_out = _outcome("expert_continuation", expert, cfg.continuation_chunks,
                         actual_handoff, parent.delay_steps, correction_start=cut)
    # Restore saved correction commands instead of drawing a second correction.
    obs, queue = restore_parent(env, parent, source)
    obs = replay_actions(env, obs, queue, corr_raw)
    boundary = snapshot(env, obs, queue)
    for key in ("state", "pending", "controller_goal_pos", "controller_goal_ori", "gripper_target"):
        if not np.allclose(boundary[key], expert[1]["initial_" + key], rtol=0, atol=1e-7):
            raise ValueError(f"Recipient handoff differs in {key}")
    student.reset(seed_for(case_seed, 202), Sampling(temperature=1., top_k=0))
    returned = labelled_segment(env, student, teacher, student, obs, queue,
        task=parent.task_id, start=actual_handoff, end=end, seed=query_seed,
        history=history, first_success=corr["first_success_step"])
    returned_out = _outcome("student_return", returned, cfg.continuation_chunks,
                           actual_handoff, parent.delay_steps, correction_start=cut)
    return HandoffCaseRecord(parent.source_id, parent, cfg.correction_chunks,
        corr["success"], corr_ctx, corr_tok,
        {"expert_continuation": expert_out, "student_return": returned_out,
         "ordinary_onpolicy": ordinary_out},
        shared_raw=corr_raw, shared_first_success=corr["first_success_step"],
        shared_actual_chunks=len(corr_tok), handoff_step=actual_handoff,
        replay_steps=3 * cut + len(corr_raw["applied_actions"]))


def run_handoff_collection(env, student, teacher, *, parents, cfg):
    return [collect_handoff_case(env, student, teacher, parent=p, cfg=cfg) for p in parents]
