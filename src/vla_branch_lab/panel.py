"""Fixed-observation probability panels and decoder-only positional interventions."""
from __future__ import annotations
from pathlib import Path
import numpy as np
from .config import Condition, load_config
from .io import atomic_json, atomic_npz, read_json, write_csv
from .plan import seed_for
from .policies.observations import OBSERVATIONS


def panel_protocol(cfg):
    return {k: cfg.serializable()[k] for k in ("suite", "seed", "task_ids", "state_ids", "settle_steps", "control_hz", "image_size")}


def panel_rows(manifest, cfg):
    if manifest["protocol"] != panel_protocol(cfg):
        raise ValueError("Fixed panel must match task, state, seed and observation settings")
    rows = manifest["observations"]
    keys = [(row["task_id"], row["state_id"]) for row in rows]
    expected = {(task, state) for task in cfg.task_ids for state in cfg.state_ids}
    if len(keys) != len(set(keys)) or set(keys) != expected:
        raise ValueError("Fixed panel must contain every requested task/state exactly once")
    for row in rows:
        if row["environment_seed"] != seed_for(cfg.seed, 0, row["task_id"], row["state_id"]):
            raise ValueError("Fixed observation was generated with a different environment seed")
        filename = Path(row["file"])
        if filename.is_absolute() or len(filename.parts) != 1 or filename.suffix != ".npz":
            raise ValueError("Each observation filename must refer to a local NPZ")
    return rows


def capture_panel(config_path, directory, gpu):
    from .runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from .envs.libero import LiberoEnvironment
    root = Path(directory).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    manifest = root / "panel.json"
    request = panel_protocol(cfg)
    if manifest.exists():
        previous = read_json(manifest)
        if previous["protocol"] != request:
            raise ValueError("Panel has different initial-observation settings")
        for row in panel_rows(previous, cfg):
            with np.load(root / row["file"], allow_pickle=False) as data:
                if not set(OBSERVATIONS.values()).issubset(data.files):
                    raise ValueError("Incomplete fixed observation")
        print(manifest)
        return
    rows = []
    for task in cfg.task_ids:
        env = LiberoEnvironment(cfg, task)
        try:
            for state in cfg.state_ids:
                env_seed = seed_for(cfg.seed, 0, task, state)
                obs, info = env.reset(state, env_seed, Condition("nominal"))
                name = f"task_{task:03d}_state_{state:03d}.npz"
                atomic_npz(root / name, **{key: np.asarray(obs[key]).copy() for key in OBSERVATIONS.values()},
                           initial_state=info["initial_state"])
                rows.append({"task_id": task, "state_id": state, "environment_seed": env_seed,
                             "file": name, "language": env.task.language})
        finally:
            env.close()
    atomic_json(manifest, {"protocol": request, "observations": rows,
                           "contains_outcome_labels": False, "physical_steps": "reset_and_settle_only"})
    print(manifest)


def read_panel(directory, cfg):
    root = Path(directory).expanduser().resolve()
    manifest = read_json(root / "panel.json")
    if manifest["protocol"] != panel_protocol(cfg):
        raise ValueError("Fixed panel must exactly match task, state, seed and observation configuration")
    observations = []
    for row in panel_rows(manifest, cfg):
        with np.load(root / row["file"], allow_pickle=False) as data:
            observations.append((row, {key: data[key].copy() for key in OBSERVATIONS.values()}))
    return observations


def distribution_metrics(p, reference):
    from .analysis.statistics import js_divergence
    p, reference = np.asarray(p, float), np.asarray(reference, float)
    if (p.ndim != 1 or p.shape != reference.shape or not len(p)
            or not np.isfinite(p).all() or not np.isfinite(reference).all()
            or np.any(p < 0) or np.any(reference < 0)
            or not np.isclose(p.sum(), 1, atol=1e-6) or not np.isclose(reference.sum(), 1, atol=1e-6)):
        raise ValueError("Compare finite normalized categorical distributions over the same vocabulary")
    positive = p > 0
    # For the full float32 softmax an exact numerical zero may occur; epsilon is
    # explicit in the output rather than interpreting finite precision as no support.
    epsilon = 1e-30
    return {"entropy_nats": float(-(p[positive] * np.log(p[positive])).sum()),
            "top1": float(p.max()), "js_to_reference_nats": js_divergence(p, reference),
            "kl_to_reference_nats": float((p[positive] * (np.log(p[positive])-np.log(np.maximum(reference[positive],epsilon)))).sum()),
            "kl_epsilon": epsilon, "numerical_zero_count": int(np.count_nonzero(p == 0))}


def score_panel(config_path, directory, output, gpu):
    from .runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from .assets import load_language
    from .policies.quest import QuestPolicy, read_checkpoint, compare_decoders
    import torch
    observations = read_panel(directory, cfg)
    embeddings = load_language(cfg)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows, reference = [], None
    for cp in cfg.checkpoints:
        policy = QuestPolicy(cfg, cp.path, embeddings)
        policy.model.requires_grad_(False)
        probabilities = np.stack([policy.first_distribution(obs, row["task_id"]) for row, obs in observations])
        if reference is None:
            reference = probabilities.copy()
        payload = read_checkpoint(cp.path)
        comparable = compare_decoders(cfg.checkpoints[0].path, cp.path)
        if not comparable["equal"]:
            raise ValueError("Comparing probability IDs requires the same skill decoder")
        atomic_npz(output / f"{cp.name}_probabilities.npz", probabilities=probabilities,
                   task_ids=np.asarray([r["task_id"] for r,_ in observations]),
                   state_ids=np.asarray([r["state_id"] for r,_ in observations]))
        for (row, _), p, baseline in zip(observations, probabilities, reference):
            metrics = payload.get("last_metrics") or {}
            rows.append({"checkpoint": cp.name, "task_id": row["task_id"], "state_id": row["state_id"],
                         "sampling_round": payload.get("update"), "environment_steps": payload.get("environment_steps"),
                         "optimizer_steps": payload.get("cumulative_optimizer_steps", metrics.get("cumulative_optimizer_steps")),
                         **distribution_metrics(p, baseline)})
        del payload, policy
        torch.cuda.empty_cache()
    write_csv(output / "fixed_panel.csv", rows)
    import pandas as pd
    summary = pd.DataFrame(rows).groupby(["checkpoint", "task_id"], sort=False)[
        ["entropy_nats", "top1", "js_to_reference_nats", "kl_to_reference_nats"]].mean().reset_index()
    write_csv(output / "fixed_panel_by_task.csv", summary.to_dict("records"))
    atomic_json(output / "settings.json", {"experiment": cfg.serializable(), "panel": str(Path(directory).resolve())})
    print(output)


def decoder_changes(decoder, base_tokens, alternatives, positions):
    """A controlled latent-coordinate intervention with all other coordinates fixed."""
    import torch
    if (not positions or len(positions) != len(alternatives)
            or len(set(positions)) != len(positions)
            or any(type(p) is not int or not 0 <= p < base_tokens.shape[-1] for p in positions)):
        raise ValueError("Provide one alternative for each distinct valid latent position")
    if base_tokens.ndim != 2 or base_tokens.shape[0] != 1:
        raise ValueError("Expected one complete skill sequence")
    with torch.no_grad():
        baseline = decoder(base_tokens)[0]
        output = []
        for position, value in zip(positions, alternatives):
            changed = base_tokens.clone()
            changed[0, position] = int(value)
            output.append((decoder(changed)[0]-baseline).float().cpu().numpy())
    return np.stack(output)


def decoder_probe(config_path, directory, output, gpu, repeats=4, positions=(0, 3, 7)):
    from .runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from .assets import load_language
    from .policies.quest import QuestPolicy
    from .policies.sampling import sample_skills, score_tokens
    import torch
    if repeats < 1 or not positions or len(set(positions)) != len(positions) or any(not 0 <= p < 8 for p in positions):
        raise ValueError("Positive repeats and distinct skill positions in 0..7 required")
    observations = read_panel(directory, cfg)
    embeddings = load_language(cfg)
    output = Path(output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    rows = []
    for cp in cfg.checkpoints:
        policy = QuestPolicy(cfg, cp.path, embeddings)
        policy.model.requires_grad_(False)
        differences, identities, original_sequences, replacements = [], [], [], []
        for row, obs in observations:
            context = policy.context(obs, row["task_id"])
            for repeat in range(repeats):
                generator = torch.Generator(device=policy.device).manual_seed(
                    seed_for(cfg.seed, 17, row["task_id"], row["state_id"], repeat))
                sample = sample_skills(policy.prior, context, policy.start_token, 8, 1., 0, generator)
                with torch.no_grad():
                    old_logp, logp = score_tokens(policy.prior, context, sample.tokens, policy.start_token, 1.)
                    # Highest-probability ALTERNATIVE at each specified position;
                    # selection depends on probabilities, never on task outcomes.
                    alternate = logp[0].clone()
                    alternate.scatter_(1, sample.tokens[0, :, None], -torch.inf)
                    choices = [int(alternate[position].argmax()) for position in positions]
                    delta = decoder_changes(policy.model.autoencoder.decode_actions, sample.tokens, choices, positions)
                    self_delta = decoder_changes(policy.model.autoencoder.decode_actions, sample.tokens,
                                                 [int(sample.tokens[0,p]) for p in positions], positions)
                    if not np.array_equal(self_delta, np.zeros_like(self_delta)):
                        raise RuntimeError("Repeated decoder evaluation differs with identical latent input")
                    for i, position in enumerate(positions):
                        changed = sample.tokens.clone()
                        changed[0, position] = choices[i]
                        new_logp, _ = score_tokens(policy.prior, context, changed, policy.start_token, 1.)
                        identity = {"checkpoint": cp.name, "task_id": row["task_id"], "state_id": row["state_id"],
                                    "repeat_id": repeat, "position": position}
                        rows.append({**identity, "original_token": int(sample.tokens[0,position]), "alternative_token": choices[i],
                                     "first_execution_mae": float(np.abs(delta[i,:cfg.executed_actions_per_chunk]).mean()),
                                     "full_prediction_mae": float(np.abs(delta[i]).mean()),
                                     "suffix_logp_change": float((new_logp[:,position+1:]-old_logp[:,position+1:]).sum())})
                        identities.append([row["task_id"],row["state_id"],repeat,position])
                        differences.append(delta[i]); original_sequences.append(sample.tokens[0].cpu().numpy())
                        replacements.append(choices[i])
        atomic_npz(output / f"{cp.name}_decoder_differences.npz", differences=np.stack(differences),
                   identities=np.asarray(identities), original_tokens=np.stack(original_sequences),
                   replacements=np.asarray(replacements))
        del policy
        torch.cuda.empty_cache()
    write_csv(output / "decoder_probe.csv", rows)
    atomic_json(output / "settings.json", {"experiment": cfg.serializable(), "positions_zero_indexed": list(positions),
                "repeats": repeats, "suffix": "held_fixed_not_resampled", "units": "normalized_OSC_action_coordinates",
                "interpretation": "decoder_dependency_not_physical_branch_feasibility"})
    print(output)
