"""Views of issued commands and measured actuator state; never rewrite raw data.

Panda's sign formatter is stateful and is called by robosuite's inner controller.
Equal sign histories from equal internal targets imply equal gripper targets.
This module does not assume one formatter call per policy/control step.
"""
from __future__ import annotations
import numpy as np

SEMANTICS = ('raw', 'panda_sign')


def effective_commands(actions, semantics='raw'):
    a = np.asarray(actions, dtype=np.float32)
    if a.shape[-1:] != (7,) or not np.isfinite(a).all():
        raise ValueError('Expected finite seven-dimensional commands')
    if semantics not in SEMANTICS:
        raise ValueError(f'Unknown command interpretation: {semantics}')
    a = np.clip(a, -1, 1).copy()
    if semantics == 'panda_sign':
        a[..., 6] = np.sign(a[..., 6])
    return a


def feature_view(features, semantics='raw'):
    """Transform only issued-action slots in the visible_commands_v1 contract.

    Last 266 entries: proprio(24), old(56), pending(56), validity(8),
    delayed_dimensions(7), past_applied(56), timing(3), candidate(56).
    Actual finger positions and masks are NOT converted to signs.
    """
    x = np.asarray(features, dtype=np.float32).copy()
    if semantics == 'raw':
        return x
    if semantics not in SEMANTICS or x.shape[-1] < 266:
        raise ValueError('Effective features require the visible_commands_v1 layout')
    numeric = x[..., -266:]
    for start in (24, 80, 151, 210):
        block = numeric[..., start:start+56].reshape(*numeric.shape[:-1], 8, 7)
        numeric[..., start:start+56] = effective_commands(block, semantics).reshape(*numeric.shape[:-1], 56)
    return x


def amplitude_plans(old, new):
    """Shared proposal and old gripper, only arm correction intensity varies."""
    old = effective_commands(old); new = effective_commands(new)
    if old.shape != (8, 7) or new.shape != (8, 7):
        raise ValueError('Dose comparison uses eight issued commands')
    result = []
    for alpha in (0., .25, .5, 1.):
        a = old.copy()
        a[:, :6] = new[:, :6] if alpha == 1. else old[:, :6] + alpha * (new[:, :6] - old[:, :6])
        result.append(a)
    return np.stack(result)


DOSE_NAMES = ('continue', 'arm_quarter', 'arm_half', 'arm_only')


def command_profile(env):
    """Read actual robot instances without calling format_action (which mutates)."""
    robot = env.env.robots[0]
    gripper = robot.gripper
    owner = next(cls for cls in type(gripper).__mro__ if 'format_action' in cls.__dict__)
    compatible = owner.__name__ == 'PandaGripper' and owner.__module__ == 'robosuite.models.grippers.panda_gripper'
    ids = [env.env.sim.model.actuator_name2id(name) for name in gripper.actuators]
    return {
        'gripper_class': type(gripper).__module__ + '.' + type(gripper).__name__,
        'formatter_owner': owner.__module__ + '.' + owner.__name__,
        'effective_semantics': 'panda_sign' if compatible else 'raw',
        'formatter_speed': float(gripper.speed),
        'actuator_names': list(gripper.actuators),
        'actuator_ctrlrange': np.asarray(env.env.sim.model.actuator_ctrlrange[ids]).tolist(),
        'arm_controller_class': type(robot.controller).__module__ + '.' + type(robot.controller).__name__,
        'model_timestep_seconds': float(env.env.sim.model.opt.timestep),
        'control_hz': env.cfg.control_hz,
        'target_update_clock': 'robosuite inner control calls, not one increment per high-level command',
    }


def measured_control(env):
    robot = env.env.robots[0]; gripper = robot.gripper
    sim = env.env.sim
    ids = [sim.model.actuator_name2id(name) for name in gripper.actuators]
    target = np.asarray(gripper.current_action, dtype=np.float64).ravel()
    # Panda resets to shape(1), then broadcasts to two fingers on first call.
    target = np.broadcast_to(target, (len(ids),)).copy()
    return {'target': target,
            'ctrl': np.asarray(sim.data.ctrl[ids], dtype=np.float64).copy(),
            'qpos': np.asarray(sim.data.qpos[robot._ref_gripper_joint_pos_indexes], dtype=np.float64).copy(),
            'qvel': np.asarray(sim.data.qvel[robot._ref_gripper_joint_vel_indexes], dtype=np.float64).copy()}


class ControlTrace:
    def __init__(self, env, semantics='raw'):
        self.env = env
        self.profile = command_profile(env)
        if semantics == 'panda_sign' and self.profile['effective_semantics'] != semantics:
            raise ValueError('panda_sign was requested for a different runtime formatter')
        self.samples = [measured_control(env)]

    def update(self):
        self.samples.append(measured_control(self.env))

    def arrays(self):
        return {'control_gripper_' + key: np.stack([s[key] for s in self.samples])
                for key in ('target', 'ctrl', 'qpos', 'qvel')}
