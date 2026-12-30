"""Paired physical execution, object displacement, settle and branching.

Adheres strictly to MethodSpec.md, ImplementationSpec.md, and code quality limits.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Sequence
import numpy as np
import torch

from ..branching.core import CAMERAS, copy_obs, replay_prefix
from ..config import Condition, Sampling
from ..envs.libero import LiberoEnvironment
from ..envs.perturbations import ActionDelay
from ..policies.quest import QuestPolicy

DEFAULT_SETTLE_STEPS = 5
FREE_JOINT_TYPE = 0
QPOS_XYZ_DIM = 3
ACTION_DIM = 7
DWELL_TAIL_STEPS = 10


@dataclass(frozen=True)
class PairCase:
    case_id: str
    suite: str
    task_id: int
    task_name: str
    initial_state_id: int
    environment_seed: int
    source_policy: str
    source_run: str
    source_episode: str
    cut_step: int
    movable_object: str
    displacement_axis: tuple[float, float, float]
    displacement_m: float
    delay_steps: int
    source_policy_seed: int = 0
    data_seed: int = 0
    optimizer_seed: int = 0
    settle_steps: int = DEFAULT_SETTLE_STEPS
    direction: int = 0


@dataclass(frozen=True)
class ContinuationOptions:
    task_id: int
    seed: int
    start_step: int
    horizon: int
    settle_success: bool = False
    settle_first_success: int | None = None
    dwell_tail_steps: int = DWELL_TAIL_STEPS


def find_free_joint_adr(model, object_name: str, env: LiberoEnvironment | None = None) -> int:
    """Match an exact LIBERO object body, never a substring or a different object."""
    target_id = None
    if env is not None:
        if hasattr(env, "object_body_ids") and object_name in env.object_body_ids:
            target_id = int(env.object_body_ids[object_name])
        elif hasattr(env, "env") and hasattr(env.env, "env") and hasattr(env.env.env, "obj_body_id") and object_name in env.env.env.obj_body_id:
            target_id = int(env.env.env.obj_body_id[object_name])
    found = []
    for j in range(model.njnt):
        body = int(model.jnt_bodyid[j])
        exact = body == target_id if target_id is not None else model.body_id2name(body) in (
            object_name, object_name + "_main", object_name + "_root")
        if model.jnt_type[j] == FREE_JOINT_TYPE and exact:
            found.append(int(model.jnt_qposadr[j]))
    if len(found) != 1:
        raise ValueError(f"Expected exactly one free joint for {object_name}, found {len(found)}")
    return found[0]


def apply_displacement(env: LiberoEnvironment, qpos_adr: int, offset: np.ndarray) -> None:
    """Displace object free joint in simulator qpos and forward kinematics."""
    env.env.sim.data.qpos[qpos_adr:qpos_adr + QPOS_XYZ_DIM] += offset
    env.env.sim.forward()
    env._finite()


def refresh_obs_without_reset(env: LiberoEnvironment) -> dict:
    """Refresh camera and proprioception observations without altering controller state."""
    env.env.sim.forward()
    env.env._update_observables(force=True)
    return copy_obs(env.env.env._get_observations())


def step_settle(env: LiberoEnvironment, queue: ActionDelay,
                steps: int = DEFAULT_SETTLE_STEPS,
                start_step: int = 0) -> tuple[dict, bool, int | None, list[bool]]:
    """Execute zero actions through delay queue; 0 steps returns fresh obs and leaves queue intact."""
    if steps < 0:
        raise ValueError("Settle steps cannot be negative")
    if steps == 0:
        fresh = refresh_obs_without_reset(env)
        return fresh, False, None, []
    zero_action = np.zeros(ACTION_DIM, dtype=np.float32)
    seen_success = False
    first_success_step = None
    success_flags = []
    last_obs = None
    for s_idx in range(steps):
        applied = queue.push(zero_action)
        obs, success, _ = env.step(applied)
        step_flag = bool(success)
        success_flags.append(step_flag)
        if step_flag and not seen_success:
            seen_success = True
            first_success_step = start_step + s_idx + 1
        last_obs = copy_obs(obs)
    return last_obs, seen_success, first_success_step, success_flags


def replay_and_branch(env: LiberoEnvironment, trace: dict, record: dict,
                      case: PairCase, variant: int, steps: int = DEFAULT_SETTLE_STEPS):
    """Replay prefix, apply physical variant (-1/0/+1), settle, return obs and queue."""
    cond = Condition("delay_two", delay_steps=case.delay_steps)
    obs, _, queue, seen = replay_prefix(env, trace, record, cond, case.cut_step)
    if seen:
        raise RuntimeError("Prefix prematurely succeeded before cut step")
    qpos_adr = find_free_joint_adr(env.env.sim.model, case.movable_object, env)
    axis = np.asarray(case.displacement_axis, dtype=np.float64)
    offset = (float(variant) * case.displacement_m) * axis
    if variant != 0:
        apply_displacement(env, qpos_adr, offset)
        immediate_obs = refresh_obs_without_reset(env)
    else:
        immediate_obs = copy_obs(obs)
    settled_obs, settle_success, settle_step, flags = step_settle(
        env, queue, steps, start_step=case.cut_step
    )
    return immediate_obs, settled_obs, queue, settle_success, settle_step


def execute_continuation(env: LiberoEnvironment, policy: QuestPolicy,
                         queue: ActionDelay, initial_obs: dict,
                         opts: ContinuationOptions):
    """Run rollout continuation from current settled state until horizon."""
    policy.reset(opts.seed, Sampling(temperature=1.0, top_k=0))
    current_step = opts.start_step
    init_flag = bool(env.env.check_success())
    success = opts.settle_success or init_flag
    first_success = opts.settle_first_success if opts.settle_success else (current_step if init_flag else None)
    success_flags = [init_flag]
    cur_dwell = 1 if init_flag else 0
    max_dwell = cur_dwell
    applied_list, proposed_list = [], []
    obs = copy_obs(initial_obs)
    while current_step < opts.horizon:
        action, _ = policy.act(obs, opts.task_id, current_step)
        applied = queue.push(env.clip_action(action))
        obs, step_success, _ = env.step(applied)
        step_flag = bool(step_success)
        success_flags.append(step_flag)
        applied_list.append(applied)
        proposed_list.append(action)
        current_step += 1
        if step_flag:
            cur_dwell += 1
            max_dwell = max(max_dwell, cur_dwell)
            if not success:
                success = True
                first_success = current_step
        else:
            cur_dwell = 0
        if success and first_success is not None and (current_step - first_success >= opts.dwell_tail_steps):
            break
    return {
        "success": success,
        "first_success_step": first_success,
        "dwell_steps": max_dwell,
        "success_flags": success_flags,
        "steps": current_step - opts.start_step,
        "applied_actions": np.asarray(applied_list, dtype=np.float32),
        "proposed_actions": np.asarray(proposed_list, dtype=np.float32)
    }


def render_appearance_nuisance(env: LiberoEnvironment, factor: float = 0.7) -> dict:
    """Render nuisance observation by changing lighting diffuse without resetting controller."""
    sim = env.env.sim
    orig_diffuse = sim.model.light_diffuse.copy()
    try:
        sim.model.light_diffuse[:] = orig_diffuse * factor
        return refresh_obs_without_reset(env)
    finally:
        sim.model.light_diffuse[:] = orig_diffuse
        refresh_obs_without_reset(env)
