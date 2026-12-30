from dataclasses import replace
from pathlib import Path
import json
import random
import numpy as np
from ..config import load_config, Condition
from ..io import atomic_json, atomic_npz
from ..plan import seed_for
from .study_config import manifest_path, state_settings


def environment_config(cfg, task):
    base = load_config(cfg['base_config'])
    return replace(base, suite=task['suite'], checkpoint_suite=task['suite'],
                   task_ids=(task['task_id'],), horizon=cfg['horizon'],
                   settle_steps=0 if cfg['family']=='oft' else cfg['settle_steps'], image_size=cfg['image_size'],
                   seed=cfg['seed'], control_hz=20,
                   torch_threads=int(cfg.get('torch_threads',base.torch_threads)),
                   recording=replace(base.recording, objects=False))


def generate_states(cfg, task):
    from ..envs.libero import LiberoEnvironment
    from robosuite.utils.errors import RandomizationError
    path = manifest_path(cfg, task)
    settings = state_settings(cfg, task)
    if path.exists():
        manifest = json.loads(path.read_text())
        if manifest['settings'] != settings:
            raise ValueError("Existing state settings differ; use another state_root")
        for attempt in manifest['attempts']:
            if attempt['status'] == 'ready' and not (path.parent/attempt['file']).is_file():
                raise FileNotFoundError(path.parent/attempt['file'])
        return manifest
    progress = path.parent/'generation_progress.json'
    attempts = []
    manifest = None
    if progress.exists():
        previous = json.loads(progress.read_text())
        if previous['settings'] != settings:
            raise ValueError("Partial generation belongs to different settings")
        attempts = previous['attempts']
        manifest = previous
    env = LiberoEnvironment(environment_config(cfg, task), task['task_id'])
    try:
        for index in range(len(attempts), cfg['screen_count']+cfg['confirm_count']):
            seed = seed_for(cfg['seed'], task['task_id'], index, 712)
            split = 'screen' if index < cfg['screen_count'] else 'confirm'
            row = dict(state_id=index, split=split, seed=seed)
            random.seed(seed)
            np.random.seed(seed)
            env.env.seed(seed)
            env.env.env.deterministic_reset = False
            # Sample each environment seed exactly once; do not resample to backfill missing slots.
            try:
                env.env.env.reset()
            except RandomizationError as exc:
                row.update(status='placement_failed', reason=str(exc))
            else:
                initial = env.state()
                observation = env.env.set_init_state(initial)
                for _ in range(settings['settle_steps']):
                    observation, _, _, _ = env.env.step(np.zeros(7, dtype=np.float32))
                env._finite()
                if env.env.check_success():
                    row.update(status='already_successful',
                               reason='Task complete after ordinary initialization')
                else:
                    filename = f"states/state_{index:04d}.npz"
                    atomic_npz(path.parent/filename, initial_state=initial,
                               settled_state=env.state())
                    row.update(status='ready', file=filename)
            attempts.append(row)
            manifest = {'settings': settings, 'task_name': env.task.name,
                        'bddl': str(env.benchmark.get_task_bddl_file_path(task['task_id'])),
                        'attempts': attempts}
            atomic_json(progress, manifest)
        atomic_json(path, manifest)
        return manifest
    finally:
        env.close()


def reset_study_state(env, task, state, seed, delay):
    if state['state_origin'] == 'benchmark':
        return env.reset(state['state_id'], seed, Condition('latency_study', delay_steps=delay))
    path = Path(state['manifest'])
    manifest = json.loads(path.read_text())
    settings = manifest['settings']
    if (settings['suite'], settings['task_id'], manifest['task_name'],
            settings['settle_steps']) != (
            task['suite'], task['task_id'], env.task.name, env.cfg.settle_steps):
        raise ValueError("State manifest does not match environment and initialization")
    matches = [r for r in manifest['attempts'] if r['state_id'] == state['state_id']]
    if len(matches) != 1 or matches[0]['split'] != state['split'] or matches[0]['status'] != 'ready':
        raise ValueError("Requested state is unavailable in the specified split")
    with np.load(path.parent/matches[0]['file'], allow_pickle=False) as data:
        obs, info = env.reset(state['state_id'], matches[0]['seed'],
                             Condition('latency_study', delay_steps=delay),
                             initial_state=data['initial_state'])
        if not np.allclose(env.state(), data['settled_state'], rtol=0, atol=1e-7):
            raise ValueError("Fresh initial state did not reproduce its settled state")
    return obs, info
