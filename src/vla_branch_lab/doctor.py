"""A real-model, real-simulator integration diagnostic before long experiments."""
from __future__ import annotations

from pathlib import Path
import numpy as np

from .config import Condition, Sampling, load_config
from .io import atomic_json
from .plan import seed_for


def doctor(config_path: str, gpu: int) -> None:
    from .runtime import configure_torch, select_gpu
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from .assets import environment_info, load_language
    from .envs.libero import LiberoEnvironment
    from .policies.quest import QuestPolicy, compare_decoders
    from .policies.sampling import score_tokens
    import torch
    embeddings = load_language(cfg)
    reports = []
    comparison = None
    if len(cfg.checkpoints) >= 2:
        comparison = compare_decoders(cfg.checkpoints[0].path, cfg.checkpoints[1].path)
    for checkpoint in cfg.checkpoints:
        policy = QuestPolicy(cfg, checkpoint.path, embeddings)
        policy.model.requires_grad_(False)
        env = LiberoEnvironment(cfg, cfg.task_ids[0])
        try:
            state_id = cfg.state_ids[0]
            env_seed = seed_for(cfg.seed, 0, cfg.task_ids[0], state_id)
            original, first_info = env.reset(state_id, env_seed, Condition("nominal"))
            changed, second_info = env.reset(state_id, env_seed, Condition("friction_low", .8))
            state_error = float(np.max(np.abs(first_info["initial_state"] - second_info["initial_state"])))
            image_error = int(np.max(np.abs(original["agentview_image"].astype(int) - changed["agentview_image"].astype(int))))
            if state_error > 1e-6 or image_error > 2:
                raise RuntimeError("Repeated resets do not produce matched initial observations")
            ratios = []
            a, b = first_info["initial_contact_friction"], second_info["initial_contact_friction"]
            if len(a) == len(b):
                for left, right in zip(a, b):
                    if left[0] > 1e-8:
                        ratios.append(right[0] / left[0])
            if ratios and not np.allclose(ratios, .8, atol=1e-4):
                raise RuntimeError(f"Requested sliding friction is not reflected in contacts: {ratios}")
            original, _ = env.reset(state_id, env_seed, Condition("nominal"))
            policy.reset(123, Sampling(1., 0))
            action, chunk = policy.act(original, cfg.task_ids[0], 0)
            context = torch.as_tensor(chunk.context, device=policy.device)[None]
            tokens = torch.as_tensor(chunk.tokens, device=policy.device)[None].long()
            with torch.no_grad():
                current, _ = score_tokens(policy.prior, context, tokens, policy.start_token, 1.)
            likelihood_error = float(np.max(np.abs(current[0].cpu().numpy() - chunk.old_log_probs)))
            if likelihood_error > 2e-3:
                raise RuntimeError(f"Autoregressive/teacher-forced likelihood mismatch: {likelihood_error}")
            # Exercise actual prior gradients, without changing any parameter.
            policy.prior.requires_grad_(True)
            current, _ = score_tokens(policy.prior, context, tokens, policy.start_token, 1.)
            (-current.mean()).backward()
            norms = [p.grad.norm().detach().cpu() for p in policy.prior.parameters() if p.grad is not None]
            grad_norm = float(torch.stack(norms).norm())
            if not np.isfinite(grad_norm) or grad_norm <= 0:
                raise RuntimeError("The real policy prior has no finite nonzero gradient")
            policy.prior.zero_grad(set_to_none=True)
            policy.model.requires_grad_(False)
            env.step(env.clip_action(action))
            pose_count = len(env.object_poses()) if cfg.recording.objects else None
            force_checked = False
            if cfg.recording.contact_forces and int(env.env.sim.data.ncon):
                env.contact_wrench(0)
                force_checked = True
            observed_contacts = env.contacts()
            reports.append({"checkpoint": checkpoint.name, **policy.resources(), **env.metadata(),
                            "context_shape": list(chunk.context.shape), "skill_shape": list(chunk.tokens.shape),
                            "action_shape": list(action.shape), "max_likelihood_error": likelihood_error,
                            "reset_state_error": state_error, "reset_camera_byte_error": image_error,
                            "observed_contact_friction_ratios": ratios, "actual_prior_gradient_norm": grad_norm,
                            "first_raw_probability_sum": float(chunk.raw_probs.sum()),
                            "tracked_object_count": pose_count, "native_force_binding_checked": force_checked,
                            "finger_object_contact_points": len(observed_contacts)})
        finally:
            env.close()
        del policy
        torch.cuda.empty_cache()
    result = {"environment": environment_info(), "decoder_comparison": comparison, "models": reports}
    target = Path(cfg.cache_dir) / "diagnostics" / f"{cfg.suite}_gpu_{gpu}.json"
    atomic_json(target, result)
    print(f"Real model / simulator diagnostics completed: {target}")
