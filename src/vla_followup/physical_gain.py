import numpy as np


class PhysicalIncrementControl:
    def __init__(self, env, gain: float):
        if not np.isfinite(gain) or gain <= 0:
            raise ValueError("Physical pose delta scale must be a finite positive number")
        self.env, self.gain = env, float(gain)
        self.before, self.after, self.boundaries = [], [], []

    def step(self, command, boundary):
        controller = self.env.env.robots[0].controller
        original = controller.scale_action
        values = []

        def scale(action):
            # Scale the physical delta after the native controller applies input clipping and meter/radian mapping.
            delta = original(action)
            values.append(delta.copy())
            return delta * self.gain

        if self.gain == 1.0:
            controller.update()
            values.append(original(command[:6]).copy())
            result = self.env.step(command)
        else:
            controller.scale_action = scale
            try:
                result = self.env.step(command)
            finally:
                controller.scale_action = original
        if len(values) != 1:
            raise RuntimeError("Expected exactly one OSC physical action conversion per control step")
        self.before.append(values[0])
        self.after.append(values[0] * self.gain)
        self.boundaries.append(boundary + 1)
        return result

    def arrays(self):
        return {
            "physical_unscaled_delta": np.asarray(self.before).reshape(-1, 6),
            "physical_scaled_delta": np.asarray(self.after).reshape(-1, 6),
            "physical_execution_boundaries": np.asarray(self.boundaries, dtype=np.int64),
        }
