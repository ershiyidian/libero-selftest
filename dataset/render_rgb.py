#!/usr/bin/env python3
"""Render dual-view RGB observations from a curated_1040 task HDF5 episode.

Uses MuJoCo offscreen rendering (``mujoco.Renderer``) driven by the stored ``scene_xml``
attribute and ``observations/integration_state`` (falling back to ``observations/state``)
to produce 256x256 ``agent_rgb`` and ``wrist_rgb`` frames exported as NPZ and/or MP4.
"""
from __future__ import annotations

import argparse
import gc
import os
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


def load_model(scene_xml: str | None, xml_override: Path | None) -> Any:
    import mujoco
    if xml_override is not None:
        return mujoco.MjModel.from_xml_path(str(xml_override.resolve()))
    if scene_xml is not None and scene_xml.strip().startswith("<"):
        return mujoco.MjModel.from_xml_string(scene_xml)
    if scene_xml is not None and Path(scene_xml).is_file():
        return mujoco.MjModel.from_xml_path(scene_xml)
    raise ValueError(
        "Unable to load MuJoCo XML from episode 'scene_xml' attribute. Pass --xml-override with a valid path."
    )


def render_episode(
    hdf5_path: Path,
    episode_name: str,
    width: int = 256,
    height: int = 256,
    agent_camera: str = "agentview",
    wrist_camera: str = "robot0_eye_in_hand",
    stride: int = 1,
    xml_override: Path | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with h5py.File(hdf5_path, "r") as h5:
        if "episodes" not in h5 or episode_name not in h5["episodes"]:
            raise KeyError(f"Episode '{episode_name}' not found under 'episodes/' in {hdf5_path}")
        ep = h5["episodes"][episode_name]
        obs = ep["observations"]
        state_key = "integration_state" if "integration_state" in obs else "state"
        states = np.asarray(obs[state_key][:], dtype=np.float64)
        actions = np.asarray(ep["actions"][:], dtype=np.float32)
        proprio = np.asarray(obs["proprio"][:], dtype=np.float32)
        action_loss_mask = np.asarray(ep["action_loss_mask"][:], dtype=np.float32)
        phase = np.asarray(ep["phase"].asstr()[:]) if "phase" in ep else np.array([], dtype=object)
        fb_steps = np.asarray(ep.attrs["fb_steps"], dtype=np.int32) if "fb_steps" in ep.attrs else np.array([], dtype=np.int32)
        scene_xml = _decode_attr_text(ep.attrs["scene_xml"]) if xml_override is None else None
        meta = {
            "episode": episode_name,
            "state_key": state_key,
            "branch": _decode_attr_text(ep.attrs.get("branch", "")),
            "physics_mechanism": _decode_attr_text(ep.attrs.get("physics_mechanism", "")),
        }

    import mujoco

    model = load_model(scene_xml, xml_override)
    model.vis.global_.offwidth = max(width, int(model.vis.global_.offwidth))
    model.vis.global_.offheight = max(height, int(model.vis.global_.offheight))
    data = mujoco.MjData(model)

    indices = list(range(0, states.shape[0], max(1, stride)))
    agent_frames = np.empty((len(indices), height, width, 3), dtype=np.uint8)
    wrist_frames = np.empty((len(indices), height, width, 3), dtype=np.uint8)

    renderer = mujoco.Renderer(model, height=height, width=width)
    try:
        for out_idx, state_idx in enumerate(indices):
            restore_state(model, data, states[state_idx])
            renderer.update_scene(data, camera=agent_camera)
            agent_frames[out_idx] = renderer.render()
            renderer.update_scene(data, camera=wrist_camera)
            wrist_frames[out_idx] = renderer.render()
    finally:
        renderer.close()
        del renderer
        gc.collect()

    t_actions = actions.shape[0]
    action_idx = [i for i in indices if i < t_actions]
    payload: dict[str, np.ndarray] = {
        "agent_rgb": agent_frames,
        "wrist_rgb": wrist_frames,
        "frame_indices": np.asarray(indices, dtype=np.int32),
        "actions": actions[action_idx] if action_idx else actions,
        "proprio": proprio[indices] if proprio.shape[0] == states.shape[0] else proprio[: len(indices)],
        "action_loss_mask": action_loss_mask[action_idx] if action_idx else action_loss_mask,
        "phase": np.asarray([str(phase[i]) for i in action_idx], dtype=str) if phase.size and action_idx else np.array([], dtype=str),
        "fb_steps": fb_steps,
    }
    return payload, meta


def write_mp4(path: Path, agent_rgb: np.ndarray, wrist_rgb: np.ndarray, fps: float) -> None:
    import imageio.v2 as imageio

    path.parent.mkdir(parents=True, exist_ok=True)
    with imageio.get_writer(
        str(path),
        format="FFMPEG",
        fps=fps,
        codec="libx264",
        quality=7,
        macro_block_size=16,
        ffmpeg_log_level="error",
    ) as writer:
        for a_frame, w_frame in zip(agent_rgb, wrist_rgb):
            writer.append_data(np.concatenate((a_frame, w_frame), axis=1))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Render 256x256 dual-view RGB frames from a curated_1040 HDF5 episode using MuJoCo."
    )
    parser.add_argument("--hdf5", type=Path, required=True, help="Path to a curated_1040 task HDF5 file.")
    parser.add_argument(
        "--episode",
        type=str,
        default="ep_00",
        help="Episode group name under episodes/ (e.g., ep_00).",
    )
    parser.add_argument(
        "--output-npz",
        type=Path,
        default=None,
        help="Optional output NPZ path containing agent_rgb, wrist_rgb, actions, proprio, and masks.",
    )
    parser.add_argument(
        "--output-mp4",
        type=Path,
        default=None,
        help="Optional output MP4 path containing side-by-side agent_rgb and wrist_rgb frames.",
    )
    parser.add_argument("--width", type=int, default=256, help="Rendered frame width in pixels.")
    parser.add_argument("--height", type=int, default=256, help="Rendered frame height in pixels.")
    parser.add_argument("--agent-camera", type=str, default="agentview", help="MuJoCo camera name for agent view.")
    parser.add_argument(
        "--wrist-camera",
        type=str,
        default="robot0_eye_in_hand",
        help="MuJoCo camera name for wrist view.",
    )
    parser.add_argument("--stride", type=int, default=1, help="Frame sampling stride over recorded states.")
    parser.add_argument("--fps", type=float, default=20.0, help="Frames per second for --output-mp4 (divided by stride).")
    parser.add_argument(
        "--xml-override",
        type=Path,
        default=None,
        help="Optional MuJoCo XML file path overriding the stored scene_xml attribute.",
    )
    parser.add_argument(
        "--egl-device",
        type=str,
        default="0",
        help="EGL GPU device ID for headless MuJoCo rendering.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_npz is None and args.output_mp4 is None:
        raise ValueError("Specify at least one of --output-npz or --output-mp4.")

    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", args.egl_device)

    payload, meta = render_episode(
        hdf5_path=args.hdf5.resolve(),
        episode_name=args.episode,
        width=args.width,
        height=args.height,
        agent_camera=args.agent_camera,
        wrist_camera=args.wrist_camera,
        stride=args.stride,
        xml_override=args.xml_override,
    )

    if args.output_npz is not None:
        out_npz = args.output_npz.resolve()
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(out_npz, **payload)
        print(f"Saved NPZ ({payload['agent_rgb'].shape[0]} frames) to {out_npz}", flush=True)

    if args.output_mp4 is not None:
        out_mp4 = args.output_mp4.resolve()
        effective_fps = max(1.0, args.fps / max(1, args.stride))
        write_mp4(out_mp4, payload["agent_rgb"], payload["wrist_rgb"], fps=effective_fps)
        print(f"Saved MP4 ({effective_fps:.1f} fps) to {out_mp4}", flush=True)

    print(
        f"Rendered {meta['episode']} from {args.hdf5.name} "
        f"(state_key={meta['state_key']}, shape={payload['agent_rgb'].shape}).",
        flush=True,
    )


if __name__ == "__main__":
    main()
