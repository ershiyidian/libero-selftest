"""Recorded replay and label-only observation of the existing execution loop."""
from pathlib import Path
import json
import numpy as np
from ..branching.core import execute
from ..config import Condition, Sampling
from ..envs.perturbations import ActionDelay
from ..feedback.revision_rollout import Segment, run_segment
from .query import query_teacher_tokens


class InapplicableSource(ValueError):
    """The observed source is complete or did not reach its selected cut."""


def read_source(parent):
    record = json.loads(Path(parent.episode_path).read_text())
    with np.load(parent.trajectory_path, allow_pickle=False) as data:
        trace = {key: data[key] for key in data.files}
    for key, value in (("suite", parent.suite), ("task_id", parent.task_id),
                       ("initial_state_id", parent.state_id), ("delay_steps", parent.delay_steps)):
        if record[key] != value:
            raise ValueError(f"Source identity mismatch at {key}: {parent.source_id}")
    if parent.cut_step > len(trace["applied_actions"]):
        raise InapplicableSource("source_did_not_reach_cut")
    if trace["success_flags"][:parent.cut_step + 1].any():
        raise InapplicableSource("source_already_succeeded_by_cut")
    return record, trace


def reset_source(env, parent):
    return env.reset(parent.state_id, parent.environment_seed,
                     Condition("native" if parent.delay_steps == 0 else "handoff_delay",
                               delay_steps=parent.delay_steps))[0]


def replay_actions(env, obs, queue, raw, count=None):
    count = len(raw["applied_actions"]) if count is None else count
    if not np.allclose(env.state(), raw["state_history"][0], rtol=0, atol=1e-8):
        raise ValueError("Recorded segment initial state does not reproduce")
    for step in range(count):
        obs, _, _, _, applied = execute(env, queue, raw["proposed_actions"][step])
        if not np.array_equal(applied, raw["applied_actions"][step]):
            raise ValueError("Replayed FIFO differs from the recorded command sequence")
    if not np.allclose(env.state(), raw["state_history"][count], rtol=0, atol=1e-7):
        raise ValueError("Recorded physical segment no longer reproduces")
    return obs


def restore_parent(env, parent, trace):
    obs = reset_source(env, parent)
    queue = ActionDelay(parent.delay_steps)
    return replay_actions(env, obs, queue, trace, parent.cut_step), queue


def stack_samples(rows, *, tokens=False):
    shape = (0, 8) if tokens else (0, 2, 384)
    dtype = np.int64 if tokens else np.float32
    return np.stack(rows).astype(dtype) if rows else np.empty(shape, dtype=dtype)


def labelled_segment(env, actor, teacher, student, obs, queue, *,
                     task, start, end, seed, expert=False, labels=True,
                     history=(), first_success=None):
    contexts, tokens, times = [], [], []

    def observe(_env, _actor, observation, _queue, step, chunk):
        if not labels:
            return
        # The learner uses its own encoder even on expert-controlled states.
        context = student.context(observation, task)[0].cpu().numpy()
        if expert:
            token = chunk.tokens.copy()  # already queried to control the expert
        else:
            teacher_context = teacher.context(observation, task)
            token, _ = query_teacher_tokens(teacher, teacher_context, seed=seed, step=step)
        contexts.append(context)
        tokens.append(token)
        times.append(step)

    summary, raw, obs, queue = run_segment(
        env, actor, obs, queue,
        Segment(task, start, end, tail_steps=0, first_success_before=first_success),
        history=history, observer=observe)
    return (summary, raw, obs, queue, stack_samples(contexts),
            stack_samples(tokens, tokens=True), tuple(times))


def verify_execution_invariance(env, student, teacher, parent, cfg):
    from ..plan import seed_for
    _, source = read_source(parent)
    results = []
    for labels in (False, True):
        obs, queue = restore_parent(env, parent, source)
        student.reset(seed_for(cfg.seed, parent.state_id, 801), Sampling(temperature=1., top_k=0))
        result = labelled_segment(env, student, teacher, student, obs, queue,
            task=parent.task_id, start=parent.cut_step,
            end=parent.cut_step + 8 * cfg.continuation_chunks, seed=cfg.seed,
            labels=labels, history=source["applied_actions"][:parent.cut_step])
        results.append((result[1], student.generator.get_state().cpu().numpy()))
    for key in ("applied_actions", "proposed_actions", "state_history", "pending_history", "chunk_tokens"):
        if not np.array_equal(results[0][0][key], results[1][0][key]):
            raise AssertionError(f"Teacher query changed executing student {key}")
    if not np.array_equal(results[0][1], results[1][1]):
        raise AssertionError("Teacher query changed executing student random state")
    return {"case_id": parent.source_id, "query_execution_identical": True,
            "steps_per_pass": len(results[0][0]["applied_actions"])}
