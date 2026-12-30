"""Paired initial-observation distributions and outcome-independent candidates."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .config import Condition, load_config
from .io import atomic_json, atomic_npz
from .plan import seed_for


def choose_candidates(early: np.ndarray, late: np.ndarray, count: int = 2,
                      pool_size: int = 20, min_early_probability: float = .005) -> list[int]:
    early, late = np.asarray(early), np.asarray(late)
    if early.shape != late.shape or early.ndim != 1:
        raise ValueError("Candidate probabilities must have the same vocabulary")
    if not np.isfinite(early).all() or not np.isfinite(late).all() or (early < 0).any() or (late < 0).any():
        raise ValueError("Probabilities must be finite and nonnegative")
    if count < 1 or pool_size < count or not 0 <= min_early_probability < 1:
        raise ValueError("Invalid candidate count, pool size or minimum probability")
    pool = np.argsort(-early, kind="stable")[:pool_size]
    pool = [int(index) for index in pool if early[index] >= min_early_probability]
    if len(pool) < count:
        raise ValueError("Insufficient candidate mass: expand discovery, not the confirmation outcomes")
    ordered = sorted(pool, key=lambda index: (-float(np.log(early[index] + 1e-12) -
                       np.log(late[index] + 1e-12)), index))
    return ordered[:count]


def probe(config_path: str, output: str, gpu: int, count: int = 2, pool_size: int = 20,
          min_early_probability: float = .005) -> None:
    from .runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from .assets import load_language
    from .envs.libero import LiberoEnvironment
    from .policies.quest import QuestPolicy, compare_decoders
    if len(cfg.checkpoints) != 2:
        raise ValueError("Probe needs an ordered pair: early/SFT then late/RL checkpoint")
    destination = Path(output).expanduser().resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    comparison = compare_decoders(cfg.checkpoints[0].path, cfg.checkpoints[1].path)
    embeddings = load_language(cfg)
    policies = [QuestPolicy(cfg, cp.path, embeddings) for cp in cfg.checkpoints]
    for policy in policies:
        policy.model.requires_grad_(False)
    records, candidate_rows = [], []
    snapshots, probabilities = [], []
    for task_id in cfg.task_ids:
        env = LiberoEnvironment(cfg, task_id)
        try:
            for state_id in cfg.state_ids:
                observation, info = env.reset(state_id, seed_for(cfg.seed, 0, task_id, state_id), Condition("nominal"))
                pair = [policy.first_distribution(observation, task_id) for policy in policies]
                if pair[0].shape != pair[1].shape:
                    raise ValueError("Checkpoint vocabulary dimensions differ")
                tokens = choose_candidates(*pair, count=count, pool_size=pool_size, min_early_probability=min_early_probability)
                records.append({"task_id": task_id, "state_id": state_id, **env.metadata()})
                candidate_rows.append({"task_id": task_id, "state_id": state_id, "tokens": tokens,
                                       "early_probabilities": pair[0][tokens].tolist(),
                                       "late_probabilities": pair[1][tokens].tolist()})
                snapshots.append(info["initial_state"])
                probabilities.append(np.stack(pair))
        finally:
            env.close()
    arrays = {"probabilities": np.stack(probabilities),
              "task_ids": np.array([row["task_id"] for row in candidate_rows]),
              "state_ids": np.array([row["state_id"] for row in candidate_rows])}
    # Different tasks can contain different object counts and state-vector lengths.
    arrays.update({f"settled_state_{index:06d}": state
                   for index, state in enumerate(snapshots)})
    atomic_npz(destination.with_suffix(".npz"), **arrays)
    atomic_json(destination, {
        "suite": cfg.suite, "seed": cfg.seed, "settle_steps": cfg.settle_steps,
        "image_size": cfg.image_size, "control_hz": cfg.control_hz,
        "checkpoints": {item.name: item.path for item in cfg.checkpoints},
        "checkpoint_order": [item.name for item in cfg.checkpoints],
        "decoder_comparison": comparison, "candidates": candidate_rows,
        "selection": {"pool_size": pool_size, "minimum_early_probability": min_early_probability,
                      "score": "log(early probability) - log(late probability)",
                      "uses_success_labels": False, "interpretation": "candidates, not proven feasible branches"},
        "tasks": records,
    })
    print(f"Saved {len(candidate_rows)} initial-state probability pairs to {destination}")
