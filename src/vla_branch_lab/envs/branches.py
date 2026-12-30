"""Observable kinematic labels, explicitly not a complete semantic skill taxonomy."""
from __future__ import annotations

import numpy as np


def direction_label(displacement) -> str:
    value = np.asarray(displacement, dtype=np.float64)
    if value.shape != (3,) or not np.isfinite(value).all():
        raise ValueError("Expected a finite three-dimensional displacement")
    axis = int(np.argmax(np.abs(value)))
    sign = "positive" if value[axis] >= 0 else "negative"
    return f"{sign}_{'xyz'[axis]}"


def approach_sector(eef_position, object_position) -> str:
    offset = np.asarray(eef_position) - np.asarray(object_position)
    if np.linalg.norm(offset[:2]) < 1e-6:
        return "overhead"
    angle = np.arctan2(offset[1], offset[0])
    index = int(np.floor((angle + np.pi / 8) / (np.pi / 4))) % 8
    return ("east", "northeast", "north", "northwest", "west", "southwest", "south", "southeast")[index]


class BranchTracker:
    def __init__(self, initial_eef, distance: float, window_steps: int):
        self.origin = np.asarray(initial_eef).copy()
        self.distance = distance
        self.window_steps = window_steps
        self.motion_label = "below_threshold"
        self.motion_step = None
        self.contact_label = "no_object_contact"
        self.contact_step = None
        self.contact_details = None

    def update(self, step: int, observation: dict, contacts: list[dict]):
        eef = np.asarray(observation["robot0_eef_pos"])
        if self.motion_step is None and step <= self.window_steps:
            displacement = eef - self.origin
            if np.linalg.norm(displacement) >= self.distance:
                self.motion_label = direction_label(displacement)
                self.motion_step = step
        if self.contact_step is None and contacts:
            # Include all simultaneous first contacts rather than silently picking one.
            labels = []
            details = []
            for contact in contacts:
                label = f"{contact['object']}:{approach_sector(eef, contact['object_position'])}"
                labels.append(label)
                details.append(contact)
            self.contact_label = "|".join(sorted(set(labels)))
            self.contact_step = step
            self.contact_details = details

    def summary(self):
        return {"motion_branch": self.motion_label, "motion_branch_step": self.motion_step,
                "contact_branch": self.contact_label, "contact_branch_step": self.contact_step,
                "first_contact_details": self.contact_details,
                "branch_interpretation": "observed_motion_and_contact_proxies"}
