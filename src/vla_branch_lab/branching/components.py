"""Small, explicit transplants of normalized Panda commands.

These mixtures are interventions, not samples from the original latent policy.
The already-committed command queue is outside this function and never edited.
"""
import numpy as np

COMPONENT_NAMES = ('continue', 'arm_only', 'gripper_only', 'replan')
COMPONENT_FACTORS = ((0, 0), (1, 0), (0, 1), (1, 1))


def component_plans(old, fresh):
    old, fresh = np.asarray(old, dtype=np.float32), np.asarray(fresh, dtype=np.float32)
    if old.shape != fresh.shape or old.ndim != 2 or old.shape[1] != 7 or len(old) < 1:
        raise ValueError('Component interventions require equal nonempty T x 7 arrays')
    if not np.isfinite(old).all() or not np.isfinite(fresh).all():
        raise ValueError('Nonfinite component command')
    old, fresh = np.clip(old, -1, 1), np.clip(fresh, -1, 1)
    arm = old.copy(); arm[:, :6] = fresh[:, :6]
    gripper = old.copy(); gripper[:, 6] = fresh[:, 6]
    return np.stack([old, arm, gripper, fresh])


def component_effects(values, names=COMPONENT_NAMES):
    """Last axis contains the four cells; retain all main and interaction effects."""
    y = np.asarray(values, dtype=float)
    if y.shape[-1] != 4 or set(names) != set(COMPONENT_NAMES) or not np.isfinite(y).all():
        raise ValueError('A complete finite four-cell design is required')
    a, b, c, d = [y[..., names.index(n)] for n in COMPONENT_NAMES]
    return {'arm_effect': ((b-a)+(d-c))/2,
            'gripper_effect': ((c-a)+(d-b))/2,
            'interaction': d-b-c+a,
            'arm_with_old_gripper': b-a, 'gripper_with_old_arm': c-a,
            'full_rewrite': d-a}
