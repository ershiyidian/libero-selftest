"""Read-only event measurements, separate from LIBERO's task-success predicate."""
from __future__ import annotations
import numpy as np


class ObjectEvents:
    """Track explicit per-object kinematic/contact proxies at control boundaries.

    Two-pad contact is NOT declared to be a secure grasp. Height increase is NOT
    declared to be successful transport. These proxies remain separate columns.
    """
    def __init__(self, initial_poses: dict, settings):
        self.names = tuple(sorted(initial_poses))
        if not self.names:
            raise ValueError("Object recording requires named physical objects")
        self.settings = settings
        self.poses = [self._array(initial_poses)]
        self.rows = {name: {"first_contact_step": None, "first_force_contact_step": None,
                           "first_bilateral_contact_step": None, "first_lift_step": None,
                           "first_post_bilateral_separation_step": None,
                           "contact_steps": 0, "bilateral_contact_steps": 0,
                           "maximum_height_increase_m": 0.0} for name in self.names}
        self.consecutive = {name: 0 for name in self.names}

    def _array(self, poses):
        if set(poses) != set(self.names):
            raise ValueError("Tracked objects changed within an episode")
        values = np.stack([np.asarray(poses[name], dtype=float) for name in self.names])
        if values.shape != (len(self.names), 7) or not np.isfinite(values).all():
            raise ValueError("Object poses must contain xyz and wxyz quaternion")
        return values

    def update(self, step: int, poses: dict, contacts: list[dict]):
        if step != len(self.poses):
            raise ValueError("Object measurements must cover consecutive control steps")
        values = self._array(poses)
        self.poses.append(values)
        for i, name in enumerate(self.names):
            row = self.rows[name]
            touching = [c for c in contacts if c["object"] == name]
            forceful = [c for c in touching if c.get("normal_force_n") is not None
                        and c["normal_force_n"] >= self.settings.contact_force_n
                        and c.get("constraint_active", False)]
            if touching:
                row["contact_steps"] += 1
                if row["first_contact_step"] is None:
                    row["first_contact_step"] = step
            if forceful and row["first_force_contact_step"] is None:
                row["first_force_contact_step"] = step
            pads = {c.get("finger_side") for c in forceful}
            bilateral = {"left", "right"}.issubset(pads)
            self.consecutive[name] = self.consecutive[name] + 1 if bilateral else 0
            row["bilateral_contact_steps"] += int(bilateral)
            if self.consecutive[name] >= self.settings.sustained_steps and row["first_bilateral_contact_step"] is None:
                row["first_bilateral_contact_step"] = step - self.settings.sustained_steps + 1
            if (row["first_bilateral_contact_step"] is not None and not touching
                    and row["first_post_bilateral_separation_step"] is None):
                row["first_post_bilateral_separation_step"] = step
            height = float(values[i, 2] - self.poses[0][i, 2])
            row["maximum_height_increase_m"] = max(row["maximum_height_increase_m"], height)
            if height >= self.settings.lift_height_m and row["first_lift_step"] is None:
                row["first_lift_step"] = step

    def summary(self):
        result = {name: dict(row) for name, row in self.rows.items()}
        if not self.settings.contact_forces:
            for row in result.values():
                row["bilateral_contact_steps"] = None
        return {"object_events": result, "object_event_definition": "control_boundary_proxies_v1",
                "contact_force_measured": self.settings.contact_forces}

    def arrays(self, control_hz: int):
        poses = np.stack(self.poses)
        return {"object_names": np.asarray(self.names), "object_poses": poses,
                "object_translation_velocity_fd": np.diff(poses[:, :, :3], axis=0) * control_hz}
