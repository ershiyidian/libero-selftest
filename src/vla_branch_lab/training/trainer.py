"""Small online RL implementation for a frozen QueST encoder/decoder and trainable prior.

This is a course experiment with full-distribution sampling, not an exact
reimplementation of every RIPT-VLA training detail. Each update uses fresh groups
of trajectories, terminal binary rewards, LOO advantages, and clipped token ratios.
"""
from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
import copy
import os
import time

import numpy as np
import torch

from ..config import Condition, Experiment, Sampling, load_config
from ..io import atomic_json, read_json
from ..plan import seed_for
from ..policies.sampling import score_tokens
from .objectives import clipped_terms, leave_one_out


def save_torch(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    try:
        with temporary.open("wb") as stream:
            torch.save(value, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def cpu_state(module) -> dict:
    return {key: value.detach().cpu().clone() for key, value in module.state_dict().items()}


def optimize_prior(policy, reference, optimizer, episodes, advantages, settings, seed: int, token_budget: int | None = None):
    """Microbatch by chunks, normalize the loss equally over sampled episodes."""
    if not episodes or len(episodes) != len(advantages):
        raise ValueError("Expected one scalar advantage per trajectory")
    advantages = np.asarray(advantages, dtype=np.float64)
    if advantages.shape != (len(episodes),) or not np.isfinite(advantages).all():
        raise ValueError("Advantages must be one finite scalar per episode")
    if any(not episode.chunks for episode in episodes):
        raise ValueError("Every training episode requires at least one action chunk")
    if any(e.summary.get("entry_distribution_source") or e.summary.get("composed_plan", False) for e in episodes):
        raise ValueError("Externally selected trajectories are not ordinary prior on-policy samples")
    if any(c.forced or getattr(c, "override_position", None) is not None
           for e in episodes for c in e.chunks):
        raise ValueError("Clamped trajectories cannot be used as ordinary on-policy data")
    if settings.loss_normalization == "fixed_budget" and (token_budget is None or token_budget < 1):
        raise ValueError("fixed_budget requires the experiment's positive maximum token budget")
    prior = policy.prior
    prior.eval()  # Preserve sampling likelihoods; gradients remain enabled.
    device = policy.device
    rng = np.random.default_rng(seed)
    sums = {"policy_loss": 0., "entropy": 0., "reference_kl": 0., "clip_fraction": 0.}
    steps, skipped_batches = 0, 0
    gradient_norms = []
    maximum_old_error = 0.
    # Check before the first optimizer update, not after PPO has changed the prior.
    with torch.no_grad():
        for episode in episodes:
            chunks = episode.chunks
            for start in range(0, len(chunks), settings.chunks_per_microbatch):
                selected = chunks[start:start + settings.chunks_per_microbatch]
                contexts = torch.as_tensor(np.stack([c.context for c in selected]), device=device)
                tokens = torch.as_tensor(np.stack([c.tokens for c in selected]), device=device).long()
                old = torch.as_tensor(np.stack([c.old_log_probs for c in selected]), device=device)
                current, _ = score_tokens(prior, contexts, tokens, policy.start_token, settings.temperature)
                maximum_old_error = max(maximum_old_error, float((current - old).abs().max()))
    if maximum_old_error > 2e-3:
        raise RuntimeError(f"Stored and recomputed behavior likelihoods disagree: max error={maximum_old_error:.6g}")
    if np.all(np.asarray(advantages) == 0) and settings.kl_coefficient == 0 and settings.entropy_coefficient == 0:
        return {**{key: None for key in sums}, "optimizer_steps": 0,
                "maximum_old_logp_error": maximum_old_error, "zero_advantage_update": True,
                "grad_norm": None, "preclip_grad_norm": None, "maximum_preclip_grad_norm": None,
                "reference_kl_measured": False, "optimization_entropy_measured": False,
                "skipped_minibatches": 0, "skip_reason": "all_advantages_zero_without_regularization"}
    last_grad_norm = 0.
    for _ in range(settings.epochs):
        order = rng.permutation(len(episodes))
        for start in range(0, len(order), settings.episodes_per_batch):
            indices = order[start:start + settings.episodes_per_batch]
            # A zero tensor gradient still permits Adam momentum/decay updates.
            # Skip an entirely signal-free minibatch, not only an entire round.
            if not np.any(advantages[indices]) and not settings.kl_coefficient and not settings.entropy_coefficient:
                optimizer.zero_grad(set_to_none=True)
                skipped_batches += 1
                continue
            items = []
            for episode_index in indices:
                chunks = episodes[episode_index].chunks
                denominator = (sum(len(c.tokens) for c in chunks)
                               if settings.loss_normalization == "episode_mean" else token_budget)
                weight = 1. / (len(indices) * denominator)
                items.extend((chunk, float(advantages[episode_index]), weight) for chunk in chunks)
            optimizer.zero_grad(set_to_none=True)
            batch_stats = {key: 0. for key in sums}
            for offset in range(0, len(items), settings.chunks_per_microbatch):
                selected = items[offset:offset + settings.chunks_per_microbatch]
                contexts = torch.as_tensor(np.stack([item[0].context for item in selected]), device=device)
                tokens = torch.as_tensor(np.stack([item[0].tokens for item in selected]), device=device).long()
                old = torch.as_tensor(np.stack([item[0].old_log_probs for item in selected]), device=device)
                advantage = torch.tensor([item[1] for item in selected], device=device)[:, None]
                weight = torch.tensor([item[2] for item in selected], device=device)[:, None]
                new, log_distribution = score_tokens(prior, contexts, tokens, policy.start_token, settings.temperature)
                ref = None
                if settings.kl_coefficient:
                    with torch.no_grad():
                        _, ref = score_tokens(reference, contexts, tokens, policy.start_token, settings.temperature)
                loss, ent, kl, clipped = clipped_terms(new, old, advantage, settings.clip_epsilon,
                                                      log_distribution, ref)
                total = ((loss + settings.kl_coefficient * kl - settings.entropy_coefficient * ent) * weight).sum()
                if not torch.isfinite(total):
                    raise FloatingPointError("Nonfinite training loss")
                total.backward()
                for key, value in (("policy_loss", loss), ("entropy", ent), ("reference_kl", kl), ("clip_fraction", clipped)):
                    batch_stats[key] += float((value.detach() * weight).sum())
            norm = torch.nn.utils.clip_grad_norm_(prior.parameters(), settings.grad_clip, error_if_nonfinite=True)
            last_grad_norm = float(norm)
            gradient_norms.append(last_grad_norm)
            optimizer.step()
            steps += 1
            for key in sums:
                sums[key] += batch_stats[key]
    values = {key: value / steps for key, value in sums.items()}
    if not settings.kl_coefficient:
        values["reference_kl"] = None
    return {**values, "optimizer_steps": steps, "maximum_old_logp_error": maximum_old_error,
            "zero_advantage_update": False, "grad_norm": last_grad_norm,
            "preclip_grad_norm": float(np.mean(gradient_norms)),
            "maximum_preclip_grad_norm": max(gradient_norms), "skipped_minibatches": skipped_batches,
            "reference_kl_measured": bool(settings.kl_coefficient), "optimization_entropy_measured": True,
            "skip_reason": None}


def train(config_path: str, gpu: int, seed: int, resume: bool = False):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, seed)
    from ..assets import environment_info, load_language
    from ..envs.libero import LiberoEnvironment
    from ..policies.quest import QuestPolicy, read_checkpoint
    from ..rollout import run_episode, save_episode
    settings = cfg.training
    if type(seed) is not int or seed < 0:
        raise ValueError("Training seed must be a nonnegative integer")
    if settings.checkpoint not in {cp.name for cp in cfg.checkpoints}:
        raise ValueError("Training checkpoint is absent from checkpoints")
    conditions = {condition.name: condition for condition in cfg.conditions}
    if set(settings.condition_names) - conditions.keys():
        raise ValueError("training.condition_names must exist in experiment.conditions")
    if any(i.mode != "none" for i in cfg.interventions):
        raise ValueError("Training uses free full-distribution sampling; evaluate interventions separately")
    root = Path(cfg.output_dir) / f"seed_{seed:03d}"
    root.mkdir(parents=True, exist_ok=True)
    import fcntl
    with (root / "training.lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise RuntimeError(f"A training process already uses {root}") from exc
        config_record = {"experiment": cfg.serializable(), "training_seed": seed,
                         "algorithm": "full_distribution_prior_only_rloo_clipped_tokens_v2"}
        config_file = root / "training_config.json"
        latest = root / "checkpoints" / "latest.pth"
        if config_file.exists():
            if not resume:
                raise FileExistsError(f"Use --resume for existing training directory: {root}")
            if read_json(config_file) != config_record:
                raise ValueError("Resume settings differ; use a new output directory for a different experiment")
        else:
            atomic_json(config_file, config_record)
        source = cfg.checkpoint(settings.checkpoint).path
        policy = QuestPolicy(cfg, source, load_language(cfg))
        policy.model.requires_grad_(False)
        policy.prior.requires_grad_(True)
        reference = copy.deepcopy(policy.prior).eval().requires_grad_(False)
        optimizer = torch.optim.AdamW(policy.prior.parameters(), lr=settings.learning_rate,
                                     weight_decay=settings.weight_decay)
        previous_update, total_env_steps, total_seconds = 0, 0, 0.
        cumulative_optimizer_steps, active_rounds = 0, 0
        if latest.exists():
            checkpoint = read_checkpoint(latest)
            policy.model.load_state_dict(checkpoint["model"], strict=True)
            reference.load_state_dict(checkpoint["reference_prior"], strict=True)
            optimizer.load_state_dict(checkpoint["optimizer"])
            previous_update = int(checkpoint["update"])
            cumulative_optimizer_steps = int(checkpoint["cumulative_optimizer_steps"])
            active_rounds = int(checkpoint["active_rounds"])
            total_env_steps = int(checkpoint["environment_steps"])
            total_seconds = float(checkpoint["training_seconds"])
            if checkpoint.get("last_metrics") is not None:
                atomic_json(root / "metrics" / f"update_{previous_update:06d}.json", checkpoint["last_metrics"])
        atomic_json(root / "hardware.json", {**environment_info(), **policy.resources(), "physical_gpu": gpu})
        atomic_json(root / "architecture.json", policy.resolved_config)
        def payload(update, last_metrics=None):
            return {"model": cpu_state(policy.model), "reference_prior": cpu_state(reference),
                    "optimizer": optimizer.state_dict(), "update": update,
                    "environment_steps": total_env_steps, "training_seconds": total_seconds,
                    "training_seed": seed, "training_settings": asdict(settings),
                    "source_checkpoint": source, "last_metrics": last_metrics,
                    "cumulative_optimizer_steps": cumulative_optimizer_steps, "active_rounds": active_rounds}
        if previous_update == 0 and not latest.exists():
            value = payload(0)
            save_torch(root / "checkpoints" / "step_000000.pth", value)
            save_torch(latest, value)
        envs = {}
        warmed = set()
        try:
            for update in range(previous_update + 1, settings.updates + 1):
                begin = time.perf_counter()
                torch.cuda.reset_peak_memory_stats()
                selection = np.random.default_rng(seed_for(seed, 3, update))
                episodes, advantage_values, group_rows = [], [], []
                reused_episodes, new_environment_steps = 0, 0
                for group in range(settings.groups_per_update):
                    task = int(selection.choice(cfg.task_ids))
                    state = int(selection.choice(settings.state_ids))
                    condition_name = (settings.condition_names[0] if len(settings.condition_names) == 1
                                      else str(selection.choice(settings.condition_names)))
                    condition = conditions[condition_name]
                    if task not in envs:
                        envs[task] = LiberoEnvironment(cfg, task)
                    env = envs[task]
                    env_seed = seed_for(seed, 4, update, group, task, state)
                    group_episodes = []
                    for repeat in range(settings.rollouts_per_group):
                        policy_seed = seed_for(seed, 5, update, group, repeat)
                        episode_id = f"update_{update:06d}_group_{group:03d}_repeat_{repeat:03d}"
                        from .rollout_cache import cached_episode
                        identity = {"update": update, "group": group, "repeat_id": repeat,
                                    "training_seed": seed, "checkpoint": "current_prior",
                                    "task_id": task, "state_id": state, "policy_seed": policy_seed,
                                    "environment_seed": env_seed, "condition": condition_name,
                                    "behavior_source_update": update - 1}
                        episode = cached_episode(root / "rollouts", episode_id, identity)
                        if episode is None:
                            episode = run_episode(cfg, env, policy, task_id=task, state_id=state,
                                                  environment_seed=env_seed, policy_seed=policy_seed,
                                                  condition=condition,
                                                  sampling=Sampling(settings.temperature, 0),
                                                  warmup=task not in warmed, capture_context=True)
                            warmed.add(task)
                            new_environment_steps += episode.summary["steps"]
                            save_episode(root / "rollouts", episode_id, episode, identity)
                        else:
                            reused_episodes += 1
                        total_env_steps += episode.summary["steps"]
                        group_episodes.append(episode)
                    rewards = torch.tensor([float(e.summary["success"]) for e in group_episodes])
                    values = leave_one_out(rewards).numpy()
                    episodes.extend(group_episodes)
                    advantage_values.extend(values.tolist())
                    group_rows.append({"task_id": task, "state_id": state, "condition": condition_name,
                                       "environment_seed": env_seed,
                                       "rewards": rewards.tolist(), "advantages": values.tolist()})
                metrics = optimize_prior(policy, reference, optimizer, episodes, advantage_values,
                                         settings, seed_for(seed, 6, update),
                                         ((cfg.horizon + cfg.executed_actions_per_chunk - 1)
                                          // cfg.executed_actions_per_chunk) * policy.length)
                cumulative_optimizer_steps += metrics["optimizer_steps"]
                active_rounds += int(metrics["optimizer_steps"] > 0)
                policy.synchronize()
                duration = time.perf_counter() - begin
                total_seconds += duration
                active_groups = sum(len(set(group["rewards"])) > 1 for group in group_rows)
                row = {"update": update, "sampling_round": update, "training_seed": seed,
                       "active_groups": active_groups, "total_groups": len(group_rows),
                       "active_group_fraction": active_groups / len(group_rows),
                       "nonzero_advantage_episodes": int(np.count_nonzero(advantage_values)),
                       "cumulative_optimizer_steps": cumulative_optimizer_steps, "active_rounds": active_rounds,
                       "loss_normalization": settings.loss_normalization,
                       "reused_completed_rollouts": reused_episodes,
                       "new_environment_steps_this_session": new_environment_steps,
                       "success_rate": float(np.mean([e.summary["success"] for e in episodes])),
                       "raw_first_entropy": float(np.mean([e.summary["first_raw_entropy"] for e in episodes])),
                       "environment_steps": total_env_steps, "update_seconds": duration,
                       "training_seconds": total_seconds,
                       "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                       "groups": group_rows, **metrics}
                # Latest state is always persisted; numbered snapshots follow save_every.
                value = payload(update, row)
                if update % settings.save_every == 0 or update == settings.updates:
                    save_torch(root / "checkpoints" / f"step_{update:06d}.pth", value)
                save_torch(latest, value)
                atomic_json(root / "metrics" / f"update_{update:06d}.json", row)
                print(f"update={update} success={row['success_rate']:.3f} "
                      f"first_H={row['raw_first_entropy']:.3f} env_steps={total_env_steps} "
                      f"optimizer_steps={row['optimizer_steps']}", flush=True)
        finally:
            for env in envs.values():
                env.close()
        print(f"Training state saved: {latest}")


def make_evaluation_config(config_path: str, training_dir: str, destination: str):
    import yaml
    cfg = load_config(config_path)
    folder = Path(training_dir).expanduser().resolve()
    training_record = read_json(folder / "training_config.json")
    source_cfg = training_record["experiment"]
    if source_cfg["suite"] != cfg.suite:
        raise ValueError("Training and evaluation suites differ")
    if set(source_cfg["training"]["state_ids"]) & set(cfg.state_ids):
        raise ValueError("Local training and evaluation initial-state indices overlap")
    initial = folder / "checkpoints" / "step_000000.pth"
    final = folder / "checkpoints" / f"step_{source_cfg['training']['updates']:06d}.pth"
    if not initial.exists() or not final.exists():
        raise FileNotFoundError("Initial and final numbered checkpoints are required")
    payload = torch.load(final, map_location="cpu", weights_only=True)
    if payload["update"] != source_cfg["training"]["updates"]:
        raise ValueError("Training has not yet reached the specified final update")
    values = cfg.serializable()
    values["name"] = f"local_{folder.name}_{cfg.name}"
    values["output_dir"] = str(folder / "evaluation" / cfg.name)
    values["checkpoints"] = [{"name": "sft", "path": str(initial)},
                              {"name": "local_rl", "path": str(final)}]
    values["training"]["state_ids"] = source_cfg["training"]["state_ids"]
    target = Path(destination).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(yaml.safe_dump(values, sort_keys=False), encoding="utf-8")
    load_config(target)
    print(target)
