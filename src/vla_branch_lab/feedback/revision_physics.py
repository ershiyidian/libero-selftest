"""Real object interventions restored from one executed parent history."""
from __future__ import annotations
from dataclasses import dataclass
import time
import numpy as np
from ..branching.core import replay_prefix, execute
from ..config import Condition
from .pairs import apply_displacement, find_free_joint_adr, refresh_obs_without_reset
from .revision_rollout import SegmentTrace, snapshot


class InapplicableSource(ValueError):
    """A predeclared physical intervention does not apply to this source."""


@dataclass
class PhysicalPoint:
    observation: dict
    queue: object
    history: np.ndarray
    snapshots: dict
    pause_arrays: dict
    first_success: int | None
    replay_seconds: float
    object_qpos_address: int


def restore_point(env, trace, record, cfg, suite, coordinate):
    condition = Condition(record["condition"], friction_scale=record["friction_scale"],
                          delay_steps=record["delay_steps"], delay_scope=record["delay_scope"])
    started = time.perf_counter()
    observation, _, queue, succeeded = replay_prefix(env, trace, record, condition, cfg.cut_step)
    replay_seconds = time.perf_counter() - started
    if succeeded:
        raise InapplicableSource("source_succeeded_before_or_at_cut")
    if any(c["object"] == suite.movable_object and c["constraint_active"] for c in env.contacts()):
        raise InapplicableSource("target_in_robot_contact_at_cut")
    qpos = find_free_joint_adr(env.env.sim.model, suite.movable_object, env)
    before = snapshot(env, observation, queue)
    if coordinate != 0:
        offset = np.asarray(cfg.displacement_axis) * cfg.offset_delta * coordinate
        apply_displacement(env, qpos, offset)
        observation = refresh_obs_without_reset(env)
    immediate = snapshot(env, observation, queue)
    pause = SegmentTrace(env, observation, queue)
    for _ in range(cfg.pause_steps):
        command = np.zeros(7, dtype=np.float32)
        observation, success, _, _, applied = execute(env, queue, command)
        pause.record(env, queue, command, applied, success, None, None)
    pause_arrays = pause.arrays()
    flags = np.flatnonzero(pause_arrays["success_flags"])
    first = cfg.cut_step + int(flags[0]) if len(flags) else None
    history = np.concatenate((trace["applied_actions"][:cfg.cut_step], pause_arrays["applied_actions"]))
    return PhysicalPoint(observation, queue, history,
        {"before": before, "immediate": immediate, "settled": snapshot(env, observation, queue)},
        pause_arrays, first, replay_seconds, qpos)


def point_arrays(point):
    result = {}
    for stage, values in point.snapshots.items():
        result.update({stage + "_" + key: value for key, value in values.items()})
    result.update({"pause_" + key: value for key, value in point.pause_arrays.items()})
    return result
