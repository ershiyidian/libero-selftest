"""Four independent GPU workers share the ordinary closed-loop runner."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import itertools
import sys
import traceback
import numpy as np
from ..io import atomic_json, read_json, write_jsonl, read_jsonl
from ..plan import seed_for
from .spec import load_switch, publish_snapshot


def make_jobs(cfg, methods):
    rows = []
    for task, state, repeat, condition, method in itertools.product(
            cfg.task_ids, cfg.state_ids, range(cfg.repeats), cfg.conditions, methods):
        rows.append({'index': len(rows), 'episode_id': f'episode_{len(rows):07d}',
                     'method': method.name, 'checkpoint': method.initial,
                     'condition': condition.name, 'intervention': 'free',
                     'task_id': task, 'state_id': state, 'repeat_id': repeat,
                     'environment_seed': seed_for(cfg.seed, task, state, 1),
                     'policy_seed': seed_for(cfg.seed, task, state, repeat, 2)})
    return rows


def prepare(spec_path):
    cfg, methods, root, snapshot = load_switch(spec_path)
    publish_snapshot(root, 'switch.json', snapshot)
    jobs = make_jobs(cfg, methods)
    write_jsonl(root / 'plan.jsonl', jobs)
    return cfg, methods, root, jobs, snapshot


def is_complete(root, job):
    path = root / 'episodes' / f"{job['episode_id']}.json"
    if not path.exists():
        return False
    record = read_json(path)
    if any(record.get(k) != v for k, v in job.items()):
        raise ValueError(f'Existing episode belongs to another job: {path}')
    from ..records import check_trajectory
    check_trajectory(root / 'trajectories' / f"{job['episode_id']}.npz", record)
    return True


def worker(spec_path, rank, world_size, gpu):
    from ..runtime import select_gpu, configure_torch
    select_gpu(gpu)
    cfg, methods, root, snapshot = load_switch(spec_path)
    configure_torch(cfg, cfg.seed)
    import torch
    from ..assets import load_language, environment_info
    from ..envs.libero import LiberoEnvironment
    from ..policies.quest import QuestPolicy
    from ..rollout import run_episode, save_episode
    from .policy import SwitchingPolicy
    embeddings = load_language(cfg)
    jobs = read_jsonl(root / 'plan.jsonl')[rank::world_size]
    bank = {}
    def get_policy(name, role):
        key = (name, role)
        if key not in bank:
            bank[key] = QuestPolicy(cfg, cfg.checkpoint(name).path, embeddings)
            bank[key].model.requires_grad_(False)
        return bank[key]
    atomic_json(root / 'workers' / f'worker_{rank}.json',
                {**environment_info(), 'physical_gpu': gpu, 'rank': rank})
    env, task = None, None
    warmed = set()
    try:
        for job in jobs:
            if is_complete(root, job):
                continue
            method = next(m for m in methods if m.name == job['method'])
            roles = {'initial': get_policy(method.initial, 'initial')}
            if method.receiver is not None:
                roles['receiver'] = get_policy(method.receiver, 'receiver')
            context_name = snapshot['context_checkpoint']
            context_policy = get_policy(context_name, 'initial') if context_name else None
            policy = SwitchingPolicy(roles, method, context_policy)
            if task != job['task_id']:
                if env is not None:
                    env.close()
                env = LiberoEnvironment(cfg, job['task_id'])
                task = job['task_id']
            condition = next(c for c in cfg.conditions if c.name == job['condition'])
            key = (task, method.name)
            torch.cuda.reset_peak_memory_stats()
            try:
                episode = run_episode(cfg, env, policy, task_id=task, state_id=job['state_id'],
                                      environment_seed=job['environment_seed'], policy_seed=job['policy_seed'],
                                      condition=condition, sampling=cfg.sampling, warmup=key not in warmed,
                                      capture_context=False)
                warmed.add(key)
                policy.annotate(episode, context_name)
                save_episode(root, job['episode_id'], episode,
                             {**job, 'suite': cfg.suite, 'physical_gpu': gpu,
                              'peak_allocated_bytes': torch.cuda.max_memory_allocated(),
                              'resident_policy_instances': len(bank),
                              'active_method_instances': len(roles),
                              'active_method_parameter_bytes': sum(sum(p.numel()*p.element_size() for p in role.model.parameters()) for role in roles.values()),
                              'memory_measurement_scope': 'worker model cache; not single-method deployment peak'})
                (root / 'errors' / f"{job['episode_id']}.json").unlink(missing_ok=True)
                print(job['episode_id'], job['method'], episode.summary['success'], flush=True)
            except Exception:
                atomic_json(root / 'errors' / f"{job['episode_id']}.json",
                            {**job, 'traceback': traceback.format_exc()})
                raise
    finally:
        if env is not None:
            env.close()


def launch(spec, gpus):
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError('Use distinct GPU IDs')
    cfg, _, root, _, _ = prepare(spec)
    from ..monitor import GPUMonitor
    from ..processes import run_processes
    commands = [([sys.executable, '-m', 'vla_branch_lab', 'switch-worker', '--spec', str(Path(spec).resolve()),
                  '--gpu', str(gpu), '--rank', str(rank), '--world-size', str(len(gpus))],
                 root / 'logs' / f'worker_{rank}.log') for rank, gpu in enumerate(gpus)]
    with GPUMonitor(root / 'telemetry', gpus, cfg.monitor_interval_seconds):
        run_processes(commands)
