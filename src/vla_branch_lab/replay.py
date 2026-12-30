"""Replay executed actions exactly once, optionally adding read-only event records."""
from dataclasses import replace
from pathlib import Path
import os
import numpy as np
from .config import load_config
from .io import atomic_json, atomic_npz, read_json


def replay(config_path: str, episode_id: str, gpu: int, output: str,
           record_events: bool = False, extra_steps: int = 0) -> None:
    from .runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    if extra_steps < 0:
        raise ValueError("extra_steps must be nonnegative")
    if record_events:
        cfg = replace(cfg, recording=replace(cfg.recording, objects=True, contact_forces=True))
    configure_torch(cfg, cfg.seed)
    from .envs.libero import LiberoEnvironment
    from .envs.events import ObjectEvents
    import imageio.v2 as imageio
    root = Path(cfg.output_dir)
    record = read_json(root / "episodes" / f"{episode_id}.json")
    with np.load(root / "trajectories" / f"{episode_id}.npz", allow_pickle=False) as data:
        actions, expected_initial, expected_final = (data[key].copy() for key in
                                                     ("applied_actions", "initial_state", "final_state"))
    condition = next(item for item in cfg.conditions if item.name == record["condition"])
    if condition.delay_scope != record.get("delay_scope", "all"):
        raise ValueError("Replay condition has a different delay scope")
    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_name(destination.stem + f".{os.getpid()}.tmp.mp4")
    env = LiberoEnvironment(cfg, record["task_id"])
    first_success, events = None, None
    contacts, extension_actions, extension_successes = [], [], []
    try:
        observation, info = env.reset(record["state_id"], record["environment_seed"], condition)
        initial_error = float(np.max(np.abs(expected_initial - info["initial_state"])))
        if initial_error > 1e-6:
            raise RuntimeError(f"Replay starts from a different physical state: {initial_error}")
        if cfg.recording.objects:
            events = ObjectEvents(env.object_poses(), cfg.recording)
        with imageio.get_writer(str(temporary), fps=cfg.control_hz, codec="libx264", macro_block_size=1) as writer:
            def record_step(obs, step):
                writer.append_data(np.concatenate((obs["agentview_image"][::-1],
                                                    obs["robot0_eye_in_hand_image"][::-1]), axis=1))
                if events is not None and step:
                    measured = env.contacts()
                    events.update(step, env.object_poses(), measured)
                    contacts.append({"step": step, "contacts": measured})
            record_step(observation, 0)
            for step, action in enumerate(actions, 1):
                # Saved applied actions already contain clipping and delay.
                observation, success, _ = env.step(action)
                if success and first_success is None:
                    first_success = step
                record_step(observation, step)
            final_error = float(np.max(np.abs(expected_final - env.state())))
            reproduction_matches = (first_success is not None) == record["success"] and final_error <= 1e-5
            if reproduction_matches and record["success"]:
                hold = np.zeros(7, dtype=np.float32)
                hold[-1] = actions[-1, -1]
                for step in range(1, extra_steps + 1):
                    observation, success, _ = env.step(hold)
                    extension_actions.append(hold.copy())
                    extension_successes.append(bool(success))
                    record_step(observation, len(actions) + step)
        os.replace(temporary, destination)
        result = {"episode_id": episode_id, "source_run": str(root), "source_success": record["success"],
                  "replay_success": first_success is not None, "first_success_step": first_success,
                  "max_initial_state_difference": initial_error, "max_final_state_difference": final_error,
                  "reproduction_matches": reproduction_matches, "video": str(destination),
                  "secondary_extension_steps": len(extension_actions),
                  "secondary_control": "zero_arm_hold_last_applied_gripper_no_extra_delay",
                  "secondary_persistent_success": all(extension_successes) if extension_successes else None,
                  "secondary_is_released_object_test": False, "contact_events": contacts,
                  **(events.summary() if events is not None else {})}
        atomic_npz(destination.with_suffix(".trace.npz"), applied_actions=actions,
                   extension_actions=np.asarray(extension_actions,dtype=np.float32).reshape(-1,7),
                   **(events.arrays(cfg.control_hz) if events is not None else {}))
        atomic_json(destination.with_suffix(".json"), result)
        if not reproduction_matches:
            raise RuntimeError(f"Replay differs; inspect {destination.with_suffix('.json')}")
        print(destination)
    finally:
        env.close()
        temporary.unlink(missing_ok=True)
