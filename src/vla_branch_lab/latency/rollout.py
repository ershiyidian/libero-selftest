import time
import numpy as np
from ..branching.core import copy_obs, execute
from ..config import Sampling
from ..feedback.revision_rollout import SegmentTrace, snapshot
from .physics import IMAGE_KEYS, PROPRIO_KEYS, IssuedGoalQueue, TranslationReferenceHistory


def target_contact(env, target):
    return any((target is None or c["object"] == target) and c["constraint_active"]
               for c in env.contacts())


class ObservedTrace:
    def __init__(self, env, obs, queue, target, images):
        self.base = SegmentTrace(env, obs, queue)
        self.target = target
        self.images = images
        self.observations = {key: [] for key in (IMAGE_KEYS if images else ()) + PROPRIO_KEYS}
        self.extra = {key: [] for key in ("eef_rotation_history", "controller_reference_pos_history", "controller_goal_pos_history",
                     "controller_goal_ori_history", "gripper_target_history", "target_contact_history")}
        self.append_observation(env, obs)
        self.timings = []
        self.goal_requests, self.goal_applied = [], []

    def append_observation(self, env, obs):
        for key in self.observations:
            self.observations[key].append(np.asarray(obs[key]).copy())
        robot = env.env.robots[0]
        robot.controller.update()
        self.extra["controller_reference_pos_history"].append(robot.controller.ee_pos.copy())
        self.extra["eef_rotation_history"].append(robot.controller.ee_ori_mat.copy())
        self.extra["controller_goal_pos_history"].append(robot.controller.goal_pos.copy())
        self.extra["controller_goal_ori_history"].append(robot.controller.goal_ori.copy())
        self.extra["gripper_target_history"].append(robot.gripper.current_action.copy())
        self.extra["target_contact_history"].append(target_contact(env, self.target))

    def arrays(self):
        result = self.base.arrays()
        result.update({key: np.asarray(values) for key, values in self.extra.items()})
        result.update({"obs_"+key: np.stack(values) for key, values in self.observations.items()})
        result["eef_history"] = result["obs_robot0_eef_pos"]
        result["gripper_history"] = result["obs_robot0_gripper_qpos"]
        if self.goal_requests:
            result["issued_goal_history"] = np.asarray(self.goal_requests)
            result["applied_goal_history"] = np.asarray(self.goal_applied)
        return result


def _goal_vector(target):
    if target is None:
        return np.full(13, np.nan)
    position, orientation, gripper = target
    return np.r_[position, orientation.ravel(), gripper]


def record_command_application(pending_timings, boundary, wall_seconds):
    timing = pending_timings.pop(boundary, None)
    if timing is not None:
        timing["first_command_applied_boundary"] = boundary
        timing["first_command_applied_wall_seconds"] = wall_seconds


def action_window(actions, start, length=8):
    values = np.asarray(actions, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 7 or not np.isfinite(values).all():
        raise ValueError("Expected a finite seven-dimensional action prediction")
    if start < 0 or length < 1 or start + length > len(values):
        raise ValueError(f"Prediction has {len(values)} steps; requested [{start}:{start+length}]")
    return values[start:start+length].copy()


def component_action_window(actions, arm_start, gripper_start, length=8):
    arm = action_window(actions, arm_start, length)
    gripper = action_window(actions, gripper_start, length)
    arm[:, 6] = gripper[:, 6]
    return arm


def channel_action_window(actions, xyz_start, rotation_start, gripper_start, length=8):
    result = action_window(actions, xyz_start, length)
    result[:, 3:6] = action_window(actions, rotation_start, length)[:, 3:6]
    result[:, 6] = action_window(actions, gripper_start, length)[:, 6]
    return result


def run_fifo(env, policy, obs, queue, *, task, target, start, horizon,
             policy_seed, gain=1., first_observation=None, history=(), images=True,
             issued_goal=False, observation_transform=None, prediction_start=0,
             arm_prediction_start=None, gripper_prediction_start=None,
             translation_control=None, issued_queue=None, command_prefix=None,
             xyz_prediction_start=None, rotation_prediction_start=None,
             xyz_gain=None, rotation_gain=None, xyz_reference_lag=None, physical_gain=None,
             allow_recorded_prefix_transform=False):
    if gain <= 0 or not np.isfinite(gain):
        raise ValueError("Arm gain must be finite and positive")
    if prediction_start < 0:
        raise ValueError("Prediction start must be nonnegative")
    arm_start = prediction_start if arm_prediction_start is None else arm_prediction_start
    gripper_start = prediction_start if gripper_prediction_start is None else gripper_prediction_start
    xyz_start = arm_start if xyz_prediction_start is None else xyz_prediction_start
    rotation_start = arm_start if rotation_prediction_start is None else rotation_prediction_start
    if arm_prediction_start is not None and (xyz_start != arm_start or rotation_start != arm_start):
        raise ValueError('Use either the shared arm index or the independent XYZ/rotation indices')
    translation_gain = gain if xyz_gain is None else xyz_gain
    angular_gain = gain if rotation_gain is None else rotation_gain
    if min(xyz_start, rotation_start, gripper_start) < 0 or any(
            not np.isfinite(v) or v <= 0 for v in (translation_gain, angular_gain)):
        raise ValueError('Invalid component index or gain')
    if xyz_reference_lag is not None and (issued_goal or translation_control is not None):
        raise ValueError('XYZ-only reference trials require the original rotation and gripper control')
    reference_control = (TranslationReferenceHistory(env, xyz_reference_lag, queue.steps, start)
                         if xyz_reference_lag is not None else None)
    if min(arm_start, gripper_start) < 0:
        raise ValueError('Component prediction starts must be nonnegative')
    prefix = np.empty((0,7),dtype=np.float32) if command_prefix is None else np.asarray(command_prefix,dtype=np.float32)
    if prefix.ndim!=2 or prefix.shape[1]!=7 or not np.isfinite(prefix).all():
        raise ValueError('Recorded command prefix requires finite seven-dimensional commands')
    transformed_prefix = len(prefix) and (translation_gain!=1 or angular_gain!=1 or xyz_start or rotation_start
                        or gripper_start or observation_transform is not None or reference_control is not None
                        or issued_goal or translation_control is not None)
    if transformed_prefix and not allow_recorded_prefix_transform:
        raise ValueError('Recorded commands cannot use another planning-time transformation')
    from .execution_control import ExecutionControl
    from vla_followup.physical_gain import PhysicalIncrementControl
    if physical_gain is not None and (issued_goal or translation_control is not None
            or reference_control is not None or translation_gain != 1 or angular_gain != 1):
        raise ValueError('Physical delta scaling applies only to the native relative interface and cannot be stacked with another delta transform')
    physical = PhysicalIncrementControl(env, physical_gain) if physical_gain is not None else None
    control = ExecutionControl(env, translation_control) if translation_control is not None else None
    if issued_queue is not None and not issued_goal:
        raise ValueError('A saved absolute target queue requires issued_goal=True')
    policy.reset(policy_seed, Sampling(temperature=1., top_k=0))
    trace = ObservedTrace(env, obs, queue, target, images)
    first = start if bool(env.env.check_success()) else None
    applied_history = list(history)
    goal_queue = (issued_queue if issued_queue is not None else IssuedGoalQueue(env, queue.steps)) if issued_goal else None
    clock = time.perf_counter()
    pending_timings = {}
    step = start
    while step < horizon and first is None:
        policy.set_execution_context(applied_history, queue.snapshot())
        observed = first_observation if step == start and first_observation is not None else obs
        if observation_transform is not None and not policy.queue:
            observed = observation_transform(env, observed, queue)
        begun = time.perf_counter()
        if step-start < len(prefix):
            action, chunk = prefix[step-start].copy(), None
        else:
            action, chunk = policy.act(observed, task, step)
        ended = time.perf_counter()
        trace.base.policy_seconds += ended-begun
        if chunk is not None and (xyz_start or rotation_start or gripper_start):
            # Select arm and gripper windows separately while retaining raw predictions for verification.
            selected = channel_action_window(chunk.full_actions, xyz_start, rotation_start, gripper_start)
            policy.queue.clear()
            policy.queue.extend(a.copy() for a in selected[1:])
            action = selected[0]
        action = action.copy()
        action[:3] *= translation_gain
        action[3:6] *= angular_gain
        if chunk is not None:
            timing = {"observation_step": step, "compute_start_step": step,
                "compute_end_step": step, "scheduled_first_command_boundary": step+queue.steps+1,
                "first_command_applied_boundary": None, "first_command_applied_wall_seconds": None,
                "observation_wall_seconds": begun-clock, "compute_start_wall_seconds": begun-clock,
                "compute_end_wall_seconds": ended-clock,
                "wallclock_does_not_advance_fifo_simulation": True,
                "prediction_start": prediction_start}
            timing.update(arm_prediction_start=xyz_start if xyz_start==rotation_start else None,
                          gripper_prediction_start=gripper_start)
            timing.update(xyz_prediction_start=xyz_start, rotation_prediction_start=rotation_start)
            trace.timings.append(timing)
            pending_timings[step+queue.steps+1] = timing
        tick = time.perf_counter()
        control_count = len(control.rows) if control is not None else 0
        if physical is not None:
            applied = queue.push(env.clip_action(action))
            new_obs, success, _ = physical.step(applied, step)
        elif reference_control is not None:
            applied = queue.push(env.clip_action(action))
            new_obs, success, _ = reference_control.step(applied, step)
        elif goal_queue is None and control is None:
            new_obs, success, _, _, applied = execute(env, queue, action)
        elif goal_queue is None:
            applied = queue.push(env.clip_action(action))
            (new_obs, success, _), applied_goal = control.relative_step(applied)
            trace.goal_requests.append(_goal_vector(applied_goal))
            trace.goal_applied.append(_goal_vector(applied_goal))
        else:
            transform = control.transform if control is not None else None
            (new_obs, success, _), clipped = goal_queue.step(action, transform)
            # Track each queued 7-DoF command source separately; executed control targets are stored separately and cannot be replayed as relative deltas.
            applied = queue.push(clipped)
            trace.goal_requests.append(_goal_vector(goal_queue.last_requested))
            trace.goal_applied.append(_goal_vector(goal_queue.last_applied))
        trace.base.environment_seconds += time.perf_counter()-tick
        if control is not None and len(control.rows) > control_count:
            control.boundaries.append(step+1)
        record_command_application(pending_timings, step+1, time.perf_counter()-clock)
        trace.base.record(env, queue, action, applied, success, chunk, None if chunk is None else chunk.context)
        trace.append_observation(env, new_obs)
        applied_history.append(applied)
        obs = new_obs
        step += 1
        if success:
            first = step
    arrays = trace.arrays()
    if physical is not None:
        arrays.update(physical.arrays())
    if control is not None:
        arrays.update(control.arrays())
    if reference_control is not None:
        arrays.update(reference_control.arrays())
    return ({"success": first is not None, "first_success_step": first, "start_step": start,
             "horizon": horizon, "total_steps": step, "restricted_steps": first if first is not None else horizon,
             "policy_calls": len(trace.base.chunks), "policy_seconds": trace.base.policy_seconds,
             "environment_seconds": trace.base.environment_seconds, "timings": trace.timings,
             "arm_gain": translation_gain if translation_gain==angular_gain else None,
             "control_representation": "historical_xyz_reference" if xyz_reference_lag else "issued_goal" if issued_goal else (
                 "physical_scaled_osc" if physical is not None else
                 "relative_osc_transformed" if control is not None else "relative_osc"),
             "prediction_start": prediction_start,
             "arm_prediction_start": xyz_start if xyz_start==rotation_start else None,
             "gripper_prediction_start": gripper_start, "translation_control": translation_control,
             "xyz_prediction_start": xyz_start, "rotation_prediction_start": rotation_start,
             "xyz_gain": translation_gain, "rotation_gain": angular_gain,
             "xyz_reference_lag": xyz_reference_lag,
             "physical_gain": physical_gain,
             "recorded_prefix_transform_enabled": bool(allow_recorded_prefix_transform),
             "privileged_contact": control.spec.privileged if control is not None else False,
             "applied_actions_are_relative_replayable": not issued_goal and control is None and not xyz_reference_lag
                 and physical_gain in (None, 1.0),
             "recorded_command_prefix_steps":len(prefix), "tail_steps": 0}, arrays)
