from dataclasses import dataclass, asdict
import numpy as np


@dataclass(frozen=True)
class Intervention:
    name: str
    xyz_gain: float = 1.0
    rotation_gain: float = 1.0
    xyz_index: int = 0
    rotation_index: int = 0
    gripper_index: int = 0
    xyz_reference_lag: int = 0
    full_issued_goal: bool = False

    def definition(self) -> dict:
        return asdict(self)


def candidates(delay: int) -> list[Intervention]:
    if delay < 0:
        raise ValueError("Delay cannot be negative")
    k = delay // 2
    m = delay - k
    return [
        Intervention("R0"),
        Intervention("GLOBAL06", xyz_gain=0.6, rotation_gain=0.6),
        Intervention("ISSUED", full_issued_goal=True),
        Intervention("ISSUED_ROT06", rotation_gain=0.6, full_issued_goal=True),
        Intervention("XYZMID", xyz_index=k, xyz_reference_lag=m),
        Intervention("XYZMID_ROT06", rotation_gain=0.6,
                     xyz_index=k, xyz_reference_lag=m),
    ]


def select_commands(prediction: np.ndarray, spec: Intervention, *, horizon: int = 8) -> np.ndarray:
    commands = np.asarray(prediction)
    if commands.ndim != 2 or commands.shape[1] != 7 or horizon < 1:
        raise ValueError("Requires (T, 7) model actions and a positive execution chunk length")
    starts = (spec.xyz_index, spec.rotation_index, spec.gripper_index)
    if min(starts) < 0 or max(starts) + horizon > len(commands):
        raise ValueError("Prediction horizon is insufficient; cannot zero-pad or shorten the execution chunk")
    if not np.isfinite(commands).all() or min(spec.xyz_gain, spec.rotation_gain) <= 0:
        raise ValueError("Actions must be finite and amplitude gain must be positive")
    result = np.empty((horizon, 7), dtype=commands.dtype)
    result[:, :3] = commands[spec.xyz_index:spec.xyz_index + horizon, :3] * spec.xyz_gain
    result[:, 3:6] = commands[spec.rotation_index:spec.rotation_index + horizon, 3:6] * spec.rotation_gain
    result[:, 6] = commands[spec.gripper_index:spec.gripper_index + horizon, 6]
    return np.clip(result, -1, 1)


def xyz_reference_goal(relative_goal: np.ndarray, current_reference: np.ndarray,
                       past_reference: np.ndarray) -> np.ndarray:
    arrays = [np.asarray(x) for x in (relative_goal, current_reference, past_reference)]
    if any(x.shape != (3,) or not np.isfinite(x).all() for x in arrays):
        raise ValueError("Requires three finite XYZ position vectors")
    return arrays[0] + arrays[2] - arrays[1]


def canonical(spec: Intervention, delay: int) -> tuple:
    # Zero-delay aliasing reflects mathematical equivalence only; run a short control-path check before merging.
    return (
        spec.xyz_gain, spec.rotation_gain, spec.xyz_index,
        spec.rotation_index, spec.gripper_index,
        spec.xyz_reference_lag, spec.full_issued_goal and delay > 0,
    )


def unique_controls(delay: int, names: list[str]) -> list[dict]:
    available = {c.name: c for c in candidates(delay)}
    seen = {}
    for name in names:
        spec = available[name]
        key = canonical(spec, delay)
        if key not in seen:
            seen[key] = {"definition": spec.definition(), "aliases": [name]}
        else:
            seen[key]["aliases"].append(name)
    return list(seen.values())
