"""Two physical/control interventions with independently testable semantics."""
from __future__ import annotations

from collections import deque
import numpy as np


class ActionDelay:
    def __init__(self, steps: int, action_dim: int = 7, scope: str = "all"):
        if type(steps) is not int or steps < 0:
            raise ValueError("Delay must be a nonnegative number of control cycles")
        if type(action_dim) is not int or action_dim < 1:
            raise ValueError("action_dim must be a positive integer")
        if scope not in {"all", "arm", "gripper"} or (scope != "all" and action_dim != 7):
            raise ValueError("arm/gripper selection requires the seven-dimensional OSC action")
        self.steps, self.action_dim, self.scope = steps, action_dim, scope
        self.mask = np.ones(action_dim, dtype=bool)
        if scope == "arm":
            self.mask[-1] = False
        elif scope == "gripper":
            self.mask[:-1] = False
        self.reset()

    def reset(self):
        self.pending = deque(np.zeros(self.action_dim, dtype=np.float32) for _ in range(self.steps))

    def push(self, proposed: np.ndarray) -> np.ndarray:
        proposed = np.asarray(proposed, dtype=np.float32)
        if proposed.shape != (self.action_dim,) or not np.isfinite(proposed).all():
            raise ValueError("Expected a finite action vector")
        self.pending.append(proposed.copy())
        delayed = self.pending.popleft()
        return np.where(self.mask, delayed, proposed).astype(np.float32, copy=False)


    def snapshot(self) -> np.ndarray:
        return np.asarray(list(self.pending), dtype=np.float32).reshape(self.steps, self.action_dim).copy()

    def restore(self, values: np.ndarray) -> None:
        values = np.asarray(values, dtype=np.float32)
        if values.shape != (self.steps, self.action_dim) or not np.isfinite(values).all():
            raise ValueError("Pending queue differs from the declared delay")
        self.pending = deque(row.copy() for row in values)


class SlidingFriction:
    """Scale all collision-capable geoms and explicit pairs from nominal values.

    Scaling both sides avoids MuJoCo's contact-combination rule cancelling a
    one-sided perturbation. Torsional and rolling friction stay unchanged.
    """
    def __init__(self, model):
        self.model = model
        self.nominal_geoms = np.array(model.geom_friction, copy=True)
        self.nominal_pairs = np.array(model.pair_friction, copy=True)
        mask = (np.asarray(model.geom_contype) != 0) | (np.asarray(model.geom_conaffinity) != 0)
        if self.nominal_pairs.shape[0]:
            mask[np.asarray(model.pair_geom1, dtype=int)] = True
            mask[np.asarray(model.pair_geom2, dtype=int)] = True
        self.geom_ids = np.flatnonzero(mask)
        if not len(self.geom_ids):
            raise ValueError("The physics model contains no collision-capable geoms")

    def restore(self):
        if self.model.geom_friction.shape != self.nominal_geoms.shape:
            raise ValueError("The physics model changed; reconstruct the environment adapter")
        self.model.geom_friction[:] = self.nominal_geoms
        self.model.pair_friction[:] = self.nominal_pairs

    def apply(self, scale: float) -> dict:
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("Friction scale must be finite and positive")
        self.restore()
        self.model.geom_friction[self.geom_ids, 0] = self.nominal_geoms[self.geom_ids, 0] * scale
        if self.nominal_pairs.shape[0]:
            self.model.pair_friction[:, :2] = self.nominal_pairs[:, :2] * scale
        expected = self.nominal_geoms[self.geom_ids, 0] * scale
        if not np.allclose(self.model.geom_friction[self.geom_ids, 0], expected):
            raise RuntimeError("The simulator did not retain the requested friction values")
        return {
            "scale": float(scale), "scope": "all_collision_geoms_and_explicit_pairs_sliding_only",
            "geom_ids": self.geom_ids.tolist(),
            "geom_names": [self.model.geom_id2name(int(i)) for i in self.geom_ids],
            "nominal_geom_sliding": self.nominal_geoms[self.geom_ids, 0].tolist(),
            "actual_geom_sliding": np.asarray(self.model.geom_friction)[self.geom_ids, 0].tolist(),
            "nominal_pair_sliding": self.nominal_pairs[:, :2].tolist(),
            "actual_pair_sliding": np.asarray(self.model.pair_friction)[:, :2].tolist(),
        }
