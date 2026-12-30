from dataclasses import dataclass
from functools import partial
import math
import numpy as np


@dataclass(frozen=True)
class TranslationControl:
    free_gain: float = 1.0
    contact_gain: float = 1.0
    direction: str = 'original'
    contact_target: str | None = None

    def __post_init__(self):
        if not np.isfinite([self.free_gain, self.contact_gain]).all() or min(self.free_gain, self.contact_gain) <= 0:
            raise ValueError('Translation gains must be finite and positive')
        if self.direction not in ('original', 'command'):
            raise ValueError(self.direction)

    @property
    def privileged(self):
        return self.free_gain != self.contact_gain

    def transform(self, position, reference, command, contact):
        error = np.asarray(position) - np.asarray(reference)
        command = np.asarray(command)
        norm = float(np.linalg.norm(command))
        no_direction = self.direction == 'command' and norm <= 1e-12
        if self.direction == 'command' and not no_direction:
            error = np.linalg.norm(error) * command / norm
        scale = self.contact_gain if contact else self.free_gain
        return np.asarray(reference) + scale * error, scale, no_direction


class ExecutionControl:
    def __init__(self, env, specification):
        self.env = env
        self.spec = TranslationControl(**specification)
        self.rows = []
        self.nominal_targets = []
        self.boundaries = []

    def transform(self, position, orientation, delayed_command):
        controller = self.env.env.robots[0].controller
        controller.update()
        contacts = self.env.contacts()
        active = any(c['constraint_active'] and (
            self.spec.contact_target is None or c['object'] == self.spec.contact_target)
            for c in contacts)
        delta = controller.scale_action(self.env.clip_action(delayed_command)[:6])[:3]
        changed, scale, no_direction = self.spec.transform(
            position, controller.ee_pos, delta, active)
        self.rows.append([float(active), scale, float(no_direction)])
        self.nominal_targets.append(np.asarray(position).copy())
        return changed, orientation

    def relative_step(self, command):
        from robosuite.utils.control_utils import set_goal_position, set_goal_orientation
        controller = self.env.env.robots[0].controller
        controller.update()
        raw = self.env.clip_action(command)
        delta = controller.scale_action(raw[:6])
        position = set_goal_position(delta[:3], controller.ee_pos,
                                     position_limit=controller.position_limits)
        orientation = controller.goal_ori.copy()
        if any(not math.isclose(float(v), 0.0) for v in delta[3:]):
            orientation = set_goal_orientation(delta[3:], controller.ee_ori_mat,
                                               orientation_limit=controller.orientation_limits)
        position, orientation = self.transform(position, orientation, raw)
        original = controller.set_goal
        controller.set_goal = partial(original, set_pos=position, set_ori=orientation)
        try:
            result = self.env.step(np.r_[np.zeros(6), raw[6]])
        finally:
            controller.set_goal = original
        return result, (position, orientation, float(raw[6]))

    def arrays(self):
        return {'execution_translation_control': np.asarray(self.rows, dtype=np.float64).reshape(-1, 3),
                'execution_translation_control_boundaries': np.asarray(self.boundaries, dtype=np.int64),
                'pre_transform_goal_position': np.asarray(self.nominal_targets, dtype=np.float64).reshape(-1, 3)}
