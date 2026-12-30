"""Shared closed-loop execution for evaluation and online training."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
import time

import numpy as np

from .config import Condition, Experiment, Sampling
from .envs.branches import BranchTracker
from .envs.perturbations import ActionDelay
from .io import atomic_json, atomic_npz


@dataclass
class Episode:
    summary: dict
    trace: dict[str, np.ndarray]
    chunks: list


def _h(probs):
    probs = np.asarray(probs, dtype=np.float64)
    positive = probs > 0
    return float(-np.sum(probs[positive] * np.log(probs[positive])))


def run_episode(cfg: Experiment, env, policy, *, task_id: int, state_id: int,
                environment_seed: int, policy_seed: int, condition: Condition,
                sampling: Sampling, first_override=None, video_path: Path | None = None,
                warmup: bool = False, capture_context: bool = False) -> Episode:
    observation, reset_info = env.reset(state_id, environment_seed, condition)
    if warmup:
        policy.warmup(observation, task_id, cfg.warmup_chunks)
    policy.reset(policy_seed, sampling, first_override)
    delay = ActionDelay(condition.delay_steps, scope=condition.delay_scope)
    tracker = BranchTracker(observation["robot0_eef_pos"], cfg.branch_distance_m, cfg.branch_window_steps)
    chunks, proposed_actions, applied_actions, eef_positions, joints, grippers = [], [], [], [], [], []
    contact_events, step_seconds, clip_events = [], [], 0
    success_flags = []
    from .envs.events import ObjectEvents
    objects = ObjectEvents(env.object_poses(), cfg.recording) if cfg.recording.objects else None
    event_seconds, video_seconds = 0.0, 0.0
    initial_observation = {key: np.asarray(value).copy() for key, value in observation.items()
                           if key in ("agentview_image", "robot0_eye_in_hand_image", "robot0_eef_pos",
                                      "robot0_joint_pos", "robot0_gripper_qpos")}
    writer, temporary_video = None, None
    if video_path is not None:
        import imageio.v2 as imageio
        video_path.parent.mkdir(parents=True, exist_ok=True)
        temporary_video = video_path.with_name(video_path.stem + f".{os.getpid()}.tmp.mp4")
        writer = imageio.get_writer(str(temporary_video), fps=cfg.control_hz / cfg.video.stride,
                                    codec="libx264", quality=7, macro_block_size=1)
    started = time.perf_counter()
    state_history = [env.state().copy()] if cfg.recording.state_history else []
    success = False
    raw_done_count = 0
    try:
        for step in range(cfg.horizon):
            if writer is not None and step % cfg.video.stride == 0:
                # Native OpenGL camera orientation stays unchanged at model input.
                video_begin = time.perf_counter()
                writer.append_data(observation["agentview_image"][::-1])
                video_seconds += time.perf_counter() - video_begin
            proposed, chunk = policy.act(observation, task_id, step)
            clipped = env.clip_action(proposed)
            clip_events += int(not np.array_equal(clipped, proposed))
            applied = delay.push(clipped)
            begin = time.perf_counter()
            observation, success, info = env.step(applied)
            step_seconds.append(time.perf_counter() - begin)
            if cfg.recording.state_history:
                state_history.append(env.state().copy())
            raw_done_count += int(info["environment_done"])
            success_flags.append(bool(success))
            if chunk is not None:
                if not capture_context:
                    chunk.context = np.empty((0,), dtype=np.float32)
                chunks.append(chunk)
            proposed_actions.append(proposed.copy())
            applied_actions.append(applied.copy())
            eef_positions.append(np.asarray(observation["robot0_eef_pos"]).copy())
            joints.append(np.asarray(observation["robot0_joint_pos"]).copy())
            grippers.append(np.asarray(observation["robot0_gripper_qpos"]).copy())
            event_begin = time.perf_counter()
            contacts = env.contacts()
            if objects is not None:
                objects.update(step + 1, env.object_poses(), contacts)
            tracker.update(step + 1, observation, contacts)
            if contacts:
                contact_events.append({"step": step + 1, "contacts": contacts})
            event_seconds += time.perf_counter() - event_begin
            if success:
                break
        if writer is not None:
            writer.append_data(observation["agentview_image"][::-1])
            writer.close()
            writer = None
            os.replace(temporary_video, video_path)
    finally:
        if writer is not None:
            writer.close()
        if temporary_video is not None:
            temporary_video.unlink(missing_ok=True)
    duration = time.perf_counter() - started
    if not chunks:
        raise RuntimeError("Policy produced no recorded chunks")
    first = chunks[0]
    inference = np.asarray([chunk.inference_seconds for chunk in chunks])
    summary = {
        **env.metadata(), "state_id": state_id, "policy_seed": policy_seed,
        "environment_seed": environment_seed, "condition": condition.name,
        "friction_scale": condition.friction_scale, "delay_steps": condition.delay_steps,
        "delay_seconds": condition.delay_steps / cfg.control_hz,
        "delay_scope": condition.delay_scope,
        "delay_initial_action": [0.0] * 7,
        "executed_actions_per_chunk": cfg.executed_actions_per_chunk,
        "replanning_hz": cfg.control_hz / cfg.executed_actions_per_chunk,
        "event_recording_seconds": event_seconds, "video_append_seconds": video_seconds,
        "entry_distribution_source": getattr(policy, "entry_source_name", None),
        "override_position": getattr(first, "override_position", None),
        "first_task_success_step": len(applied_actions) if success else None,
        "sampling_temperature": sampling.temperature, "sampling_top_k": sampling.top_k,
        "success": bool(success), "end_reason": "success" if success else "horizon",
        "steps": len(applied_actions), "simulated_seconds": len(applied_actions) / cfg.control_hz,
        "wall_seconds": duration, "reset_seconds": reset_info["reset_seconds"],
        "policy_seconds": float(inference.sum()), "environment_seconds": float(np.sum(step_seconds)),
        "latency_p50_seconds": float(np.quantile(inference, .5)),
        "latency_p95_seconds": float(np.quantile(inference, .95)),
        "policy_calls": len(chunks), "action_clip_steps": clip_events,
        "environment_done_count": raw_done_count,
        "first_token": int(first.tokens[0]), "original_first_token": first.original_first_token,
        "first_forced": first.forced, "first_raw_entropy": _h(first.raw_probs),
        "first_behavior_entropy": 0.0 if first.forced else _h(first.behavior_probs),
        "first_policy_behavior_entropy": _h(first.behavior_probs),
        "first_raw_top1": float(first.raw_probs.max()),
        "first_behavior_top1": 1.0 if first.forced else float(first.behavior_probs.max()),
        "first_raw_effective_tokens": float(np.exp(_h(first.raw_probs))),
        "friction": reset_info["friction"], "initial_contact_friction": reset_info["initial_contact_friction"],
        "contact_events": contact_events, **tracker.summary(),
        "video": str(video_path) if video_path else None,
        **(objects.summary() if objects is not None else {}),
    }
    trace = {
        "proposed_actions": np.stack(proposed_actions), "applied_actions": np.stack(applied_actions),
        "success_flags": np.asarray(success_flags, dtype=bool),
        "eef_positions": np.stack(eef_positions), "joint_positions": np.stack(joints),
        "gripper_positions": np.stack(grippers), "step_seconds": np.asarray(step_seconds),
        "initial_state": reset_info["initial_state"], "assigned_state": reset_info["assigned_state"],
        "final_state": env.state(), "initial_eef": initial_observation["robot0_eef_pos"],
        "initial_agentview": initial_observation["agentview_image"],
        "initial_wristview": initial_observation["robot0_eye_in_hand_image"],
        "initial_joints": initial_observation["robot0_joint_pos"],
        "initial_gripper": initial_observation["robot0_gripper_qpos"],
        "chunk_steps": np.asarray([chunk.step for chunk in chunks]),
        "chunk_tokens": np.stack([chunk.tokens for chunk in chunks]),
        "chunk_old_log_probs": np.stack([chunk.old_log_probs for chunk in chunks]),
        "chunk_inference_seconds": inference,
        "first_raw_probs": first.raw_probs,
        "first_policy_behavior_probs": first.behavior_probs,
        "first_behavior_probs": (np.eye(len(first.behavior_probs), dtype=np.float32)[int(first.tokens[0])]
                                  if first.forced else first.behavior_probs),
    }
    if cfg.recording.full_plans:
        if any(c.full_actions is None for c in chunks):
            raise ValueError("Full-plan recording requires complete decoder predictions")
        trace["chunk_action_predictions"] = np.stack([c.full_actions for c in chunks])
    if cfg.recording.state_history:
        trace["state_history"] = np.stack(state_history)
    if objects is not None:
        trace.update(objects.arrays(cfg.control_hz))
    if cfg.recording.profile_policy:
        summary["policy_phase_seconds"] = {
            name: float(sum((c.phase_seconds or {}).get(name, 0.) for c in chunks))
            for name in ("observation_encoding", "prior_and_entry_source", "decoder")}
    if capture_context:
        trace["chunk_contexts"] = np.stack([chunk.context for chunk in chunks])
        trace["chunk_raw_probs"] = np.stack([chunk.raw_probs for chunk in chunks])
        trace["chunk_behavior_probs"] = np.stack([chunk.behavior_probs for chunk in chunks])
        trace["chunk_original_first_tokens"] = np.asarray([chunk.original_first_token for chunk in chunks])
    return Episode(summary, trace, chunks)


def save_episode(directory: Path, episode_id: str, episode: Episode, extra: dict) -> None:
    # A JSON record is published only after the corresponding trajectory is complete.
    trace = directory / "trajectories" / f"{episode_id}.npz"
    atomic_npz(trace, **episode.trace)
    atomic_json(directory / "episodes" / f"{episode_id}.json",
                {**episode.summary, **extra, "trajectory": str(trace), "record_version": 2})
