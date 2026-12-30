"""Unit tests for the translational contact-stall detector (Sections 4 and 5)."""
import numpy as np


def detect_stalls(
    wrist_positions: np.ndarray,
    commanded_deltas: np.ndarray,
    window: int = 8,
    min_cmd_m: float = 0.02,
    max_travel_ratio: float = 0.25,
    cooldown: int = 10,
) -> list[int]:
    """Detect translational stall events with window W and cooldown debouncing."""
    n = len(commanded_deltas)
    assert len(wrist_positions) == n + 1
    triggers: list[int] = []
    last_trigger = -cooldown - 1
    for t in range(window, n + 1):
        cmd_travel = float(np.linalg.norm(commanded_deltas[t - window : t], axis=-1).sum())
        meas_travel = float(np.linalg.norm(wrist_positions[t] - wrist_positions[t - window]))
        if cmd_travel >= min_cmd_m and meas_travel <= max_travel_ratio * cmd_travel:
            if t - last_trigger >= cooldown:
                triggers.append(t)
                last_trigger = t
    return triggers


def test_no_false_trigger_during_free_motion():
    steps = 40
    cmd = np.tile(np.array([0.005, 0.0, 0.0]), (steps, 1))
    pos = np.vstack([np.zeros((1, 3)), np.cumsum(cmd, axis=0)])
    assert detect_stalls(pos, cmd, window=8, min_cmd_m=0.02, max_travel_ratio=0.25) == []


def test_no_false_trigger_when_idle():
    steps = 40
    cmd = np.zeros((steps, 3))
    pos = np.zeros((steps + 1, 3))
    assert detect_stalls(pos, cmd, window=8, min_cmd_m=0.02, max_travel_ratio=0.25) == []


def test_detects_stall_with_debounce_cooldown():
    steps = 50
    cmd = np.tile(np.array([0.005, 0.0, 0.0]), (steps, 1))
    pos = np.zeros((steps + 1, 3))
    # Free motion for steps 0..9, then blocked (zero measured travel) for steps 10..49
    for t in range(1, steps + 1):
        pos[t] = pos[t - 1] + (cmd[t - 1] if t <= 10 else 0.0)
    triggers = detect_stalls(pos, cmd, window=8, min_cmd_m=0.02, max_travel_ratio=0.25, cooldown=12)
    assert len(triggers) >= 1
    assert triggers[0] >= 16  # window must span the stalled interval
    for a, b in zip(triggers, triggers[1:]):
        assert b - a >= 12
