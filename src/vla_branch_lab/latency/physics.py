from collections import deque
from functools import partial
import math
import numpy as np
from ..branching.core import copy_obs, execute
from ..config import Condition
from ..envs.perturbations import ActionDelay
from ..feedback.revision_rollout import snapshot

IMAGE_KEYS = ("agentview_image", "robot0_eye_in_hand_image")
PROPRIO_KEYS = ("robot0_joint_pos", "robot0_eef_pos", "robot0_gripper_qpos")


def mixed_observation(current, future, mode):
    if mode not in ("B0", "B1", "B2", "B3"):
        raise ValueError(f"Unknown input condition: {mode}")
    result = copy_obs(current)
    keys = (() if mode == "B0" else PROPRIO_KEYS if mode == "B1"
            else IMAGE_KEYS if mode == "B2" else IMAGE_KEYS + PROPRIO_KEYS)
    for key in keys:
        result[key] = np.asarray(future[key]).copy()
    return result


def restore_source(env, record, arrays, cut):
    obs, _ = env.reset(record["initial_state_id"], record["environment_seed"],
                       Condition("latency_source", delay_steps=record["delay_steps"]))
    queue = ActionDelay(record["delay_steps"])
    if not 0 <= cut <= len(arrays["applied_actions"]):
        raise ValueError("The requested source boundary is unavailable")
    if not np.allclose(env.state(), arrays["state_history"][0], rtol=0, atol=1e-8):
        raise ValueError("Source reset does not reproduce")
    for step in range(cut):
        obs, _, _, _, applied = execute(env, queue, arrays["proposed_actions"][step])
        if not np.array_equal(applied, arrays["applied_actions"][step]):
            raise ValueError("Source command queue does not reproduce")
    actual = snapshot(env, obs, queue)
    comparisons = {"state": arrays["state_history"][cut], "pending": arrays["pending_history"][cut],
                   "controller_goal_pos": arrays["controller_goal_pos_history"][cut],
                   "controller_goal_ori": arrays["controller_goal_ori_history"][cut],
                   "gripper_target": arrays["gripper_target_history"][cut]}
    for key, expected in comparisons.items():
        if not np.allclose(actual[key], expected, rtol=0, atol=1e-7):
            raise ValueError(f"Source restoration differs at {key}")
    return obs, queue


def preview_pending(env, obs, queue):
    first = None
    for boundary in range(1, queue.steps+1):
        # Appended zero commands sit behind the queued actions; this preview executes only already-committed actions.
        obs, success, _, _, _ = execute(env, queue, np.zeros(7, np.float32))
        if success and first is None:
            first = boundary
    return copy_obs(obs), first


class IssuedGoalQueue:
    def __init__(self, env, delay):
        self.env = env
        self.queue = deque([None] * delay)
        self.command_queue = deque([np.zeros(7, np.float32) for _ in range(delay)])
        controller = env.env.robots[0].controller
        self.last_orientation = controller.goal_ori.copy()
        self.last_requested = None
        self.last_applied = None

    def step(self, command, position_transform=None):
        from robosuite.utils.control_utils import set_goal_position, set_goal_orientation
        controller = self.env.env.robots[0].controller
        controller.update()
        raw = self.env.clip_action(command)
        delta = controller.scale_action(raw[:6])
        position = set_goal_position(delta[:3], controller.ee_pos, position_limit=controller.position_limits)
        if any(not math.isclose(float(v), 0.0) for v in delta[3:]):
            self.last_orientation = set_goal_orientation(delta[3:], controller.ee_ori_mat,
                                                        orientation_limit=controller.orientation_limits)
        target = (position, self.last_orientation.copy(), float(raw[6]))
        self.queue.append(target)
        self.command_queue.append(raw.copy())
        delayed_command = self.command_queue.popleft()
        applied = self.queue.popleft()
        self.last_requested, self.last_applied = target, applied
        if applied is None:
            return self.env.step(np.zeros(7, np.float32)), raw
        pos, ori, gripper = applied
        if position_transform is not None:
            pos, ori = position_transform(pos, ori, delayed_command)
            self.last_applied = (pos, ori, gripper)
        # Use the controller's public absolute target parameters to avoid round-trip rotation matrix conversion drift.
        original = controller.set_goal
        controller.set_goal = partial(original, set_pos=pos, set_ori=ori)
        try:
            result = self.env.step(np.r_[np.zeros(6), gripper])
        finally:
            controller.set_goal = original
        return result, raw


class TranslationReferenceHistory:
    def __init__(self, env, lag, delay, start=0):
        if not isinstance(lag, int) or not 0 <= lag <= delay:
            raise ValueError('XYZ reference lag must be an integer between zero and delay')
        if start and lag:
            raise ValueError('Historical XYZ references require a complete prefix replay from boundary zero')
        self.env, self.lag, self.delay = env, lag, delay
        self.positions = deque(maxlen=lag + 1)
        self.rows = []

    def step(self, command, boundary):
        from robosuite.utils.control_utils import set_goal_position
        controller = self.env.env.robots[0].controller
        controller.update()
        self.positions.append(controller.ee_pos.copy())
        warmup = boundary < self.delay
        reference = self.positions[0] if self.lag else controller.ee_pos.copy()
        self.rows.append((boundary, -1 if warmup else boundary-self.lag, reference.copy()))
        if warmup or self.lag == 0:
            return self.env.step(command)
        if len(self.positions) != self.lag+1:
            raise ValueError('XYZ reference history is incomplete')
        delta = controller.scale_action(command[:6])
        goal = set_goal_position(delta[:3], reference, position_limit=controller.position_limits)
        original = controller.set_goal
        controller.set_goal = partial(original, set_pos=goal)
        try:
            return self.env.step(command)
        finally:
            controller.set_goal = original

    def arrays(self):
        return {'xyz_reference_execution_steps': np.array([r[0] for r in self.rows], dtype=np.int64),
                'xyz_reference_steps': np.array([r[1] for r in self.rows], dtype=np.int64),
                'xyz_reference_positions': np.array([r[2] for r in self.rows], dtype=np.float64).reshape(-1,3)}
