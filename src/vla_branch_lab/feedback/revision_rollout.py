"""One recorded execution loop for evaluations, suffixes, and new roll-ins."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from ..branching.core import copy_obs, execute
from ..policies.observations import OBSERVATIONS


@dataclass(frozen=True)
class Segment:
    task_id: int
    start_step: int
    horizon: int
    tail_steps: int = 10
    pause_at: int = -1
    pause_steps: int = 0
    first_success_before: int | None = None


def snapshot(env, observation, queue):
    robot = env.env.robots[0]
    values = {"state": env.state(), "pending": queue.snapshot(),
              "success": np.asarray(bool(env.env.check_success())),
              "controller_goal_pos": np.asarray(robot.controller.goal_pos).copy(),
              "controller_goal_ori": np.asarray(robot.controller.goal_ori).copy(),
              "gripper_target": np.asarray(robot.gripper.current_action).copy(),
              "actuator_ctrl": np.asarray(env.env.sim.data.ctrl).copy(),
              "light_diffuse": env.env.sim.model.light_diffuse.copy()}
    values.update({key: np.asarray(observation[key]).copy() for key in OBSERVATIONS.values()})
    return values


class SegmentTrace:
    def __init__(self, env, observation, queue):
        self.initial = snapshot(env, observation, queue)
        self.states = [env.state()]
        self.pending = [queue.snapshot()]
        self.flags = [bool(env.env.check_success())]
        self.applied, self.proposed, self.chunks, self.student_contexts = [], [], [], []
        self.environment_seconds = self.policy_seconds = self.context_seconds = 0.0

    def record(self, env, queue, proposed, applied, flag, chunk, context):
        self.applied.append(applied.copy())
        self.proposed.append(np.asarray(proposed).copy())
        self.states.append(env.state())
        self.pending.append(queue.snapshot())
        self.flags.append(bool(flag))
        if chunk is not None:
            self.chunks.append(chunk)
            self.student_contexts.append(context)

    def arrays(self):
        arrays = {"state_history": np.stack(self.states), "pending_history": np.stack(self.pending),
                  "success_flags": np.asarray(self.flags, dtype=bool),
                  "applied_actions": np.asarray(self.applied, dtype=np.float32).reshape(-1, 7),
                  "proposed_actions": np.asarray(self.proposed, dtype=np.float32).reshape(-1, 7)}
        arrays.update({"initial_" + k: value for k, value in self.initial.items()})
        arrays["chunk_steps"] = np.asarray([c.step for c in self.chunks], dtype=np.int64)
        if self.chunks:
            arrays["chunk_tokens"] = np.stack([c.tokens for c in self.chunks])
            arrays["chunk_contexts"] = np.stack([c.context for c in self.chunks])
            arrays["student_contexts"] = np.stack(self.student_contexts)
            arrays["chunk_action_predictions"] = np.stack([c.full_actions for c in self.chunks])
        else:
            arrays["chunk_tokens"] = np.empty((0, 8), dtype=np.int64)
            arrays["chunk_contexts"] = np.empty((0, 2, 384), dtype=np.float32)
            arrays["student_contexts"] = np.empty((0, 2, 384), dtype=np.float32)
            arrays["chunk_action_predictions"] = np.empty((0, 32, 7), dtype=np.float32)
        return arrays


def longest_true_run(flags):
    current = longest = 0
    for flag in flags:
        current = current + 1 if flag else 0
        longest = max(longest, current)
    return longest


def run_segment(env, policy, observation, queue, segment: Segment, *,
                history=(), context_policy=None, observer=None):
    trace = SegmentTrace(env, observation, queue)
    first = segment.first_success_before
    if first is None and trace.flags[0]:
        first = segment.start_step
    step, obs = segment.start_step, copy_obs(observation)
    applied_history = list(history)
    pause_active = False
    while step < segment.horizon:
        if first is not None and step >= first + segment.tail_steps:
            break
        if step == segment.pause_at:
            pause_active = first is None
        paused = pause_active and segment.pause_at <= step < segment.pause_at + segment.pause_steps
        policy.set_execution_context(applied_history, queue.snapshot())
        started = time.perf_counter()
        action, chunk = (np.zeros(7, dtype=np.float32), None) if paused else policy.act(obs, segment.task_id, step)
        trace.policy_seconds += time.perf_counter() - started
        context = None
        if chunk is not None:
            started = time.perf_counter()
            context = (chunk.context if context_policy is None else
                       context_policy.context(obs, segment.task_id)[0].cpu().numpy())
            trace.context_seconds += time.perf_counter() - started
            if observer is not None:
                observer(env, policy, obs, queue, step, chunk)
        started = time.perf_counter()
        obs, success, _, _, applied = execute(env, queue, action)
        trace.environment_seconds += time.perf_counter() - started
        trace.record(env, queue, action, applied, success, chunk, context)
        applied_history.append(applied)
        step += 1
        if success and first is None:
            first = step
    summary = {"success": first is not None, "first_success_step": first,
               "start_step": segment.start_step, "total_steps": step,
               "executed_segment_steps": step - segment.start_step,
               "horizon": segment.horizon, "restricted_steps": first if first is not None else segment.horizon,
               "tail_steps": 0 if first is None else max(0, step - first),
               "longest_success_run_observations": longest_true_run(trace.flags),
               "success_flags_include_initial": True, "policy_calls": len(trace.chunks),
               "environment_seconds": trace.environment_seconds, "policy_seconds": trace.policy_seconds,
               "extra_context_seconds": trace.context_seconds,
               "deadlines": {str(d): first is not None and first <= d for d in (64, 128, 256, 600)}}
    return summary, trace.arrays(), obs, queue
