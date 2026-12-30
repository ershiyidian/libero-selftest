"""Bounded real-model update diagnostic; rewards always come from the simulator."""
from pathlib import Path
import copy
import numpy as np
from ..config import Condition, Sampling, load_config
from ..io import atomic_json
from ..plan import seed_for


def changed_parameters(before, model):
    import torch
    after = model.state_dict()
    return [name for name in before if not torch.equal(before[name], after[name].detach().cpu())]


def update_check(config_path, output, gpu, max_groups=4):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg = load_config(config_path)
    configure_torch(cfg, cfg.seed)
    from ..assets import load_language
    from ..envs.libero import LiberoEnvironment
    from ..policies.quest import QuestPolicy
    from ..rollout import run_episode, save_episode
    from .trainer import cpu_state, optimize_prior
    from .objectives import leave_one_out
    import torch
    if max_groups < 1:
        raise ValueError("max_groups must be positive")
    target = Path(output).expanduser().resolve()
    target.mkdir(parents=True, exist_ok=True)
    policy = QuestPolicy(cfg, cfg.checkpoint(cfg.training.checkpoint).path, load_language(cfg))
    policy.model.requires_grad_(False)
    policy.prior.requires_grad_(True)
    reference = copy.deepcopy(policy.prior).requires_grad_(False)
    before = {k: v.clone() for k, v in cpu_state(policy.model).items()}
    rng = np.random.default_rng(seed_for(cfg.seed, 21))
    outcome = {"real_update_covered": False, "max_groups": max_groups, "groups": []}
    conditions = {c.name: c for c in cfg.conditions}
    names = cfg.training.condition_names
    if set(names) - conditions.keys():
        raise ValueError("Diagnostic training conditions are absent from cfg.conditions")
    for group in range(max_groups):
        condition = conditions[names[group % len(names)]]
        task, state = int(rng.choice(cfg.task_ids)), int(rng.choice(cfg.training.state_ids))
        env = LiberoEnvironment(cfg, task)
        episodes = []
        try:
            for repeat in range(cfg.training.rollouts_per_group):
                episode = run_episode(cfg, env, policy, task_id=task, state_id=state,
                    environment_seed=seed_for(cfg.seed,22,group), policy_seed=seed_for(cfg.seed,23,group,repeat),
                    condition=condition, sampling=Sampling(cfg.training.temperature,0),
                    warmup=repeat==0, capture_context=True)
                episodes.append(episode)
                save_episode(target / "rollouts", f"group_{group:03d}_repeat_{repeat:03d}", episode,
                             {"group":group,"repeat_id":repeat,"checkpoint":"diagnostic_only"})
        finally:
            env.close()
        rewards = torch.tensor([float(e.summary["success"]) for e in episodes])
        outcome["groups"].append({"task_id":task,"state_id":state,"condition":condition.name,"rewards":rewards.tolist()})
        advantages = leave_one_out(rewards).numpy()
        if not np.any(advantages):
            continue
        optimizer = torch.optim.AdamW(policy.prior.parameters(), lr=cfg.training.learning_rate,
                                       weight_decay=cfg.training.weight_decay)
        metrics = optimize_prior(policy, reference, optimizer, episodes, advantages, cfg.training,
            seed_for(cfg.seed,24,group), ((cfg.horizon+cfg.executed_actions_per_chunk-1)//cfg.executed_actions_per_chunk)*8)
        changed = changed_parameters(before,policy.model)
        prior_names = {"policy_prior."+name for name in policy.prior.state_dict()}
        outside = [name for name in changed if name not in prior_names]
        if outside or not changed:
            raise RuntimeError(f"Unexpected update scope: changed={len(changed)}, outside_prior={outside}")
        outcome.update({"real_update_covered":True,"changed_tensor_count":len(changed),
                        "frozen_tensors_unchanged":True,"metrics":metrics})
        break
    outcome["interpretation"] = ("Real terminal rewards produced a verified prior-only update" if outcome["real_update_covered"]
                                 else "No mixed-reward group occurred within the fixed diagnostic budget; update path remains untested")
    atomic_json(target / "update_check.json",outcome)
    print(target / "update_check.json")
