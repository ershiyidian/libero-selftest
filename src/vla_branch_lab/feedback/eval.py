"""Evaluation protocol for closed-loop evaluation under nominal, geometric, and appearance perturbations.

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
from ..config import Condition, Sampling
from ..envs.libero import LiberoEnvironment
from ..envs.perturbations import ActionDelay
from ..policies.quest import QuestPolicy
from .pairs import (
    apply_displacement, find_free_joint_adr, refresh_obs_without_reset, step_settle
)

DEFAULT_HORIZON = 600
DEFAULT_CUT_STEP = 32
DEFAULT_SETTLE_STEPS = 5
DELAY_STEPS = 2
ACTION_DIM = 7
UNSEEN_DISPLACEMENT_M = 0.015
APPEARANCE_LIGHT_FACTOR = 0.7
DEADLINES = (64, 128, 256, 600)

GOAL_TASK_ID = 5
GOAL_OBJECT = "plate_1"
SPATIAL_TASK_ID = 0
SPATIAL_OBJECT = "akita_black_bowl_1"


@dataclass(frozen=True)
class EvalCase:
    case_id: str
    suite: str
    task_id: int
    initial_state_id: int
    repeat: int
    condition: str
    policy_name: str
    checkpoint_path: str
    seed: int
    displacement_axis: tuple[float, float, float] = (1.0, 0.0, 0.0)
    displacement_m: float = UNSEEN_DISPLACEMENT_M
    direction: int = 1
    is_normal_start: bool = True
    delay_steps: int = DELAY_STEPS
    settle_steps: int = DEFAULT_SETTLE_STEPS


def get_policy_checkpoint(suite: str, pol_name: str) -> str:
    if pol_name == "ript":
        return f"checkpoints/LIBERO_{suite.split('_')[1].upper()}_ript.pth"
    if pol_name == "sft":
        return f"checkpoints/LIBERO_{suite.split('_')[1].upper()}_sft.pth"
    return f"outputs/feedback_revision/fits/{suite}_{pol_name}/final.pth"


def build_eval_cases(policies: Sequence[str] = ("ript", "sft", "TT", "BT", "TB"),
                     conditions: Sequence[str] = ("native", "continuous_100ms", "legacy_pause_100ms",
                                                  "unseen_geometric", "appearance_nuisance"),
                     states: Sequence[int] = tuple(range(8, 16)),
                     repeats: int = 2,
                     is_normal_start: bool = True) -> list[EvalCase]:
    cases = []
    suites_tasks = [("libero_goal", GOAL_TASK_ID), ("libero_spatial", SPATIAL_TASK_ID)]
    for suite, task_id in suites_tasks:
        s_tag = suite.split("_")[1]
        for cond in conditions:
            delay = 0 if cond == "native" else DELAY_STEPS
            settle = DEFAULT_SETTLE_STEPS if cond == "legacy_pause_100ms" else 0
            for st in states:
                for rep in range(repeats):
                    env_seed = 100000 + st * 1000 + rep * 37
                    for pol in policies:
                        ckpt = get_policy_checkpoint(suite, pol)
                        cid = f"eval_{s_tag}_t{task_id}_{cond}_s{st:02d}_r{rep}_{pol}"
                        cases.append(EvalCase(
                            case_id=cid, suite=suite, task_id=task_id, initial_state_id=st,
                            repeat=rep, condition=cond, policy_name=pol,
                            checkpoint_path=ckpt, seed=env_seed,
                            delay_steps=delay, settle_steps=settle,
                            is_normal_start=is_normal_start
                        ))
    return cases


def _apply_displacement_for_case(env: LiberoEnvironment, case: EvalCase) -> None:
    obj_name = GOAL_OBJECT if case.suite == "libero_goal" else SPATIAL_OBJECT
    q_adr = find_free_joint_adr(env.env.sim.model, obj_name)
    axis = np.asarray(case.displacement_axis, dtype=np.float64)
    offset = float(case.direction) * case.displacement_m * axis
    apply_displacement(env, q_adr, offset)


def run_single_eval_episode(env: LiberoEnvironment, policy: QuestPolicy,
                            case: EvalCase) -> dict:
    cond = Condition("eval_cond", delay_steps=case.delay_steps)
    initial_obs, _ = env.reset(case.initial_state_id, case.seed, cond)
    queue = ActionDelay(steps=case.delay_steps, action_dim=ACTION_DIM)
    policy.reset(case.seed + 7919, Sampling(temperature=1.0, top_k=0))

    sim = env.env.sim
    orig_diffuse = sim.model.light_diffuse.copy()
    try:
        if case.condition == "appearance_nuisance":
            sim.model.light_diffuse[:] = orig_diffuse * APPEARANCE_LIGHT_FACTOR
            sim.forward()
            obs = refresh_obs_without_reset(env)
        else:
            obs = copy_obs(initial_obs)

        if case.condition == "unseen_geometric" and case.is_normal_start:
            _apply_displacement_for_case(env, case)
            obs = refresh_obs_without_reset(env)

        success = False
        first_success = None
        step = 0

        # If evaluating shared fork (not normal-start)
        if case.condition == "unseen_geometric" and not case.is_normal_start:
            while step < DEFAULT_CUT_STEP:
                action, _ = policy.act(obs, case.task_id, step)
                applied = queue.push(env.clip_action(action))
                obs, step_success, _ = env.step(applied)
                step += 1
                if step_success and not success:
                    success, first_success = True, step
            _apply_displacement_for_case(env, case)
            obs, settle_success, s_step, _ = step_settle(env, queue, case.settle_steps, start_step=step)
            step += case.settle_steps
            if settle_success and not success:
                success, first_success = True, s_step

        while step < DEFAULT_HORIZON:
            action, _ = policy.act(obs, case.task_id, step)
            applied = queue.push(env.clip_action(action))
            obs, step_success, _ = env.step(applied)
            step += 1
            if step_success and not success:
                success, first_success = True, step
            if success and first_success is not None and (step - first_success >= 10):
                break
    finally:
        sim.model.light_diffuse[:] = orig_diffuse
        sim.forward()

    deadlines = {str(d): bool(first_success is not None and first_success <= d) for d in DEADLINES}
    restricted = min(first_success, DEFAULT_HORIZON) if success and first_success else DEFAULT_HORIZON
    tail = max(0, step - first_success) if success and first_success else 0

    return {
        "case_id": case.case_id, "suite": case.suite, "task_id": case.task_id,
        "condition": case.condition, "initial_state_id": case.initial_state_id,
        "repeat": case.repeat, "policy_name": case.policy_name,
        "success": success, "first_success_step": first_success,
        "total_steps": step, "restricted_steps": restricted, "tail_steps": tail,
        "deadlines": deadlines, "is_normal_start": case.is_normal_start
    }
