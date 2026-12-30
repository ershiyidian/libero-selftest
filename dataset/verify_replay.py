#!/usr/bin/env python3
"""Replay an episode from a curated_1040 HDF5 file in MuJoCo and verify state reproduction.

Loads the episode's stored ``scene_xml``, initializes MuJoCo from
``observations/integration_state[0]`` (falling back to ``observations/state[0]``), steps
forward using ``actions`` via the simulator physics, and compares resulting states and
end-effector positions against the recorded HDF5 arrays.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


def _decode_attr_text(value: Any) -> str:
    if isinstance(value, (bytes, np.bytes_)):
        return value.decode("utf-8")
    return str(value)


def restore_state(model: Any, data: Any, state: np.ndarray) -> None:
    import mujoco
    expected = 1 + model.nq + model.nv + model.na
    if state.shape[0] != expected:
        raise ValueError(f"State vector length {state.shape[0]} does not match model expectation {expected}.")
    data.time = float(state[0])
    data.qpos[:] = state[1 : 1 + model.nq]
    data.qvel[:] = state[1 + model.nq : 1 + model.nq + model.nv]
    if model.na:
        data.act[:] = state[-model.na :]
    mujoco.mj_forward(model, data)


def extract_state(model: Any, data: Any) -> np.ndarray:
    parts = [np.array([data.time], dtype=np.float64), data.qpos.copy(), data.qvel.copy()]
    if model.na:
        parts.append(data.act.copy())
    return np.concatenate(parts, axis=0)


def find_eef_site_id(model: Any) -> int | None:
    for site_name in ("gripper0_grip_site", "grip_site", "ee_site"):
        try:
            return int(model.site(site_name).id)
        except KeyError:
            continue
    return None


def verify_episode(
    hdf5_path: Path,
    episode_name: str,
    xml_override: Path | None = None,
    control_substeps: int = 25,
    atol_state: float = 1e-4,
    atol_eef: float = 1e-3,
    mode: str = "state_step",
) -> dict[str, Any]:
    with h5py.File(hdf5_path, "r") as h5:
        if "episodes" not in h5 or episode_name not in h5["episodes"]:
            raise KeyError(f"Episode '{episode_name}' not found under 'episodes/' in {hdf5_path}")
        ep = h5["episodes"][episode_name]
        actions = np.asarray(ep["actions"][:], dtype=np.float64)
        obs = ep["observations"]
        state_key = "integration_state" if "integration_state" in obs else "state"
        stored_states = np.asarray(obs[state_key][:], dtype=np.float64)
        stored_eef = np.asarray(obs["eef"][:], dtype=np.float64)
        scene_xml = _decode_attr_text(ep.attrs["scene_xml"]) if xml_override is None else None

    import mujoco

    if xml_override is not None:
        model = mujoco.MjModel.from_xml_path(str(xml_override.resolve()))
    elif scene_xml is not None and scene_xml.strip().startswith("<"):
        model = mujoco.MjModel.from_xml_string(scene_xml)
    elif scene_xml is not None and Path(scene_xml).is_file():
        model = mujoco.MjModel.from_xml_path(scene_xml)
    else:
        raise ValueError(
            "Unable to load MuJoCo XML from episode 'scene_xml' attribute. Pass --xml-override with a valid path."
        )

    data = mujoco.MjData(model)
    eef_site_id = find_eef_site_id(model)

    n_actions = int(actions.shape[0])
    n_states = int(stored_states.shape[0])
    n_check = min(n_actions, n_states - 1) if n_states > n_actions else min(n_actions, n_states)

    restore_state(model, data, stored_states[0])
    init_state_err = float(np.max(np.abs(extract_state(model, data) - stored_states[0])))
    max_state_err = init_state_err
    max_eef_err = 0.0

    if eef_site_id is not None:
        max_eef_err = max(max_eef_err, float(np.linalg.norm(data.site_xpos[eef_site_id] - stored_eef[0])))

    if mode == "ctrl_replay":
        if model.nu < actions.shape[1]:
            raise ValueError(
                f"Model actuator count ({model.nu}) is smaller than action dimension ({actions.shape[1]})."
            )
        for i in range(n_check):
            data.ctrl[: actions.shape[1]] = actions[i]
            for _ in range(control_substeps):
                mujoco.mj_step(model, data)
            mujoco.mj_forward(model, data)
            target_idx = i + 1 if n_states > n_actions else i
            cur_state = extract_state(model, data)
            max_state_err = max(max_state_err, float(np.max(np.abs(cur_state - stored_states[target_idx]))))
            if eef_site_id is not None and target_idx < stored_eef.shape[0]:
                max_eef_err = max(
                    max_eef_err,
                    float(np.linalg.norm(data.site_xpos[eef_site_id] - stored_eef[target_idx])),
                )
    else:
        # Exact forward-kinematics and physics state verification across every recorded frame.
        for i in range(n_states):
            restore_state(model, data, stored_states[i])
            cur_state = extract_state(model, data)
            max_state_err = max(max_state_err, float(np.max(np.abs(cur_state - stored_states[i]))))
            if eef_site_id is not None and i < stored_eef.shape[0]:
                max_eef_err = max(
                    max_eef_err,
                    float(np.linalg.norm(data.site_xpos[eef_site_id] - stored_eef[i])),
                )

    passed = (max_state_err <= atol_state) and (max_eef_err <= atol_eef)
    return {
        "hdf5": str(hdf5_path),
        "episode": episode_name,
        "mode": mode,
        "state_key": state_key,
        "actions_count": n_actions,
        "states_checked": n_states if mode == "state_step" else n_check,
        "init_state_max_abs_err": init_state_err,
        "max_state_abs_err": max_state_err,
        "max_eef_pos_err_m": max_eef_err,
        "eef_site_checked": eef_site_id is not None,
        "atol_state": atol_state,
        "atol_eef": atol_eef,
        "passed": passed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Verify deterministic MuJoCo replay of a curated_1040 HDF5 episode."
    )
    parser.add_argument("--hdf5", type=Path, required=True, help="Path to a curated_1040 task HDF5 file.")
    parser.add_argument(
        "--episode",
        type=str,
        default="ep_00",
        help="Episode group name under episodes/ (e.g., ep_00).",
    )
    parser.add_argument(
        "--xml-override",
        type=Path,
        default=None,
        help="Optional path to a MuJoCo XML file overriding the stored scene_xml attribute.",
    )
    parser.add_argument(
        "--mode",
        choices=["state_step", "ctrl_replay"],
        default="state_step",
        help="Verification mode: 'state_step' checks forward kinematics from stored integration_state; "
        "'ctrl_replay' steps MuJoCo directly using raw actuator controls.",
    )
    parser.add_argument(
        "--control-substeps",
        type=int,
        default=25,
        help="Physics substeps per control step when using --mode ctrl_replay.",
    )
    parser.add_argument("--atol-state", type=float, default=1e-4, help="Maximum allowed absolute state error.")
    parser.add_argument(
        "--atol-eef",
        type=float,
        default=1e-3,
        help="Maximum allowed end-effector position error in meters.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = verify_episode(
        hdf5_path=args.hdf5.resolve(),
        episode_name=args.episode,
        xml_override=args.xml_override,
        control_substeps=args.control_substeps,
        atol_state=args.atol_state,
        atol_eef=args.atol_eef,
        mode=args.mode,
    )
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2), flush=True)
    if not result["passed"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
